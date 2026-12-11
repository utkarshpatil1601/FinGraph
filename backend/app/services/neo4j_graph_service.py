from functools import lru_cache
from typing import Any

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

from app.core.config import settings


class Neo4jConfigurationError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _driver():
    if not settings.neo4j_password:
        raise Neo4jConfigurationError("Neo4j password is not configured")
    return GraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_username, settings.neo4j_password),
    )


def get_account_graph(
    account_ref: str,
    transaction_limit: int = 50,
) -> dict[str, Any] | None:
    """Return a bounded account neighborhood without exposing fraud labels."""
    driver = _driver()
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, str]] = {}

    def add_node(label: str, node_id: str, properties: dict[str, Any]):
        key = f"{label}:{node_id}"
        nodes[key] = {
            "id": key,
            "label": label,
            "properties": properties,
        }
        return key

    account_key = f"Account:{account_ref}"

    try:
        with driver.session() as session:
            account = session.run(
                """
                MATCH (a:Account {id: $account_ref})
                RETURN a.id AS id,
                    a.sent_count AS sent_count,
                    a.received_count AS received_count
                """,
                account_ref=account_ref,
            ).single()

            if account is None:
                return None

            account_properties = {
                key: account[key]
                for key in ("sent_count", "received_count")
                if account[key] is not None
            }
            add_node("Account", account_ref, account_properties)

            relationship_rows = session.run(
                """
                MATCH (a:Account {id: $account_ref})-[r]->(n)
                WHERE type(r) IN $relationship_types
                RETURN type(r) AS relationship_type,
                    labels(n)[0] AS label,
                    n.id AS node_id
                ORDER BY relationship_type, node_id
                """,
                account_ref=account_ref,
                relationship_types=[
                    "USES_DEVICE",
                    "USES_IP",
                    "USES_MERCHANT",
                    "LOGIN_FROM",
                ],
            )
            for row in relationship_rows:
                label = row["label"]
                node_id = str(row["node_id"])
                node_key = add_node(label, node_id, {})
                edge_type = row["relationship_type"]
                edge_id = f"{edge_type}:{account_key}:{node_key}"
                edges[edge_id] = {
                    "id": edge_id,
                    "source": account_key,
                    "target": node_key,
                    "type": edge_type,
                }

            connected_count = session.run(
                """
                MATCH (a:Account {id: $account_ref})-[:SENT|RECEIVED]->(t:Transaction)
                RETURN count(DISTINCT t) AS transaction_count
                """,
                account_ref=account_ref,
            ).single()["transaction_count"]

            transaction_rows = session.run(
                """
                MATCH (a:Account {id: $account_ref})-[r:SENT|RECEIVED]->(t:Transaction)
                WITH a, r, t
                ORDER BY t.step DESC, t.id DESC
                LIMIT $transaction_limit
                OPTIONAL MATCH (t)-[:SENT_BY|RECEIVED_BY]->(other:Account)
                WHERE other.id <> a.id
                RETURN type(r) AS direction,
                    t.id AS transaction_id,
                    t.type AS transaction_type,
                    t.amount AS amount,
                    t.step AS step,
                    other.id AS other_account_id
                ORDER BY step DESC, transaction_id DESC
                """,
                account_ref=account_ref,
                transaction_limit=transaction_limit,
            )

            returned_transactions = set()
            for row in transaction_rows:
                transaction_id = str(row["transaction_id"])
                transaction_key = add_node(
                    "Transaction",
                    transaction_id,
                    {
                        "type": row["transaction_type"],
                        "amount": row["amount"],
                        "step": row["step"],
                    },
                )
                returned_transactions.add(transaction_id)

                direction = row["direction"]
                account_to_transaction_type = direction
                account_edge_id = (
                    f"{account_to_transaction_type}:{account_key}:{transaction_key}"
                )
                edges[account_edge_id] = {
                    "id": account_edge_id,
                    "source": account_key,
                    "target": transaction_key,
                    "type": account_to_transaction_type,
                }

                other_account_id = row["other_account_id"]
                if other_account_id is not None:
                    other_key = add_node("Account", str(other_account_id), {})
                    other_edge_type = (
                        "RECEIVED_BY" if direction == "SENT" else "SENT_BY"
                    )
                    other_edge_id = (
                        f"{other_edge_type}:{transaction_key}:{other_key}"
                    )
                    edges[other_edge_id] = {
                        "id": other_edge_id,
                        "source": transaction_key,
                        "target": other_key,
                        "type": other_edge_type,
                    }

        return {
            "account_ref": account_ref,
            "nodes": list(nodes.values()),
            "edges": list(edges.values()),
            "connected_transaction_count": connected_count,
            "returned_transaction_count": len(returned_transactions),
            "truncated": connected_count > len(returned_transactions),
        }
    except Neo4jError:
        raise


def get_transaction_context(transaction_ref: str) -> dict[str, Any] | None:
    """Return transaction participants and their real relationship IDs."""
    driver = _driver()
    try:
        with driver.session() as session:
            transaction = session.run(
                """
                MATCH (t:Transaction {id: $transaction_ref})
                OPTIONAL MATCH (sender:Account)-[:SENT]->(t)
                OPTIONAL MATCH (receiver:Account)-[:RECEIVED]->(t)
                RETURN t.id AS transaction_ref,
                    t.type AS transaction_type,
                    t.amount AS amount,
                    t.step AS step,
                    collect(DISTINCT sender.id) AS senders,
                    collect(DISTINCT receiver.id) AS receivers
                """,
                transaction_ref=transaction_ref,
            ).single()

            if transaction is None:
                return None

            participants = []
            for role, account_refs in (
                ("sender", transaction["senders"]),
                ("receiver", transaction["receivers"]),
            ):
                for account_ref in filter(None, account_refs):
                    entity_rows = session.run(
                        """
                        MATCH (a:Account {id: $account_ref})-[r]->(n)
                        WHERE type(r) IN $relationship_types
                        RETURN type(r) AS relationship,
                            labels(n)[0] AS label,
                            n.id AS id
                        ORDER BY relationship, id
                        """,
                        account_ref=account_ref,
                        relationship_types=[
                            "USES_DEVICE",
                            "USES_IP",
                            "USES_MERCHANT",
                            "LOGIN_FROM",
                        ],
                    )
                    participants.append({
                        "role": role,
                        "account_ref": account_ref,
                        "entities": [dict(row) for row in entity_rows],
                    })

            return {
                "transaction_ref": transaction["transaction_ref"],
                "transaction_type": transaction["transaction_type"],
                "amount": transaction["amount"],
                "step": transaction["step"],
                "participants": participants,
            }
    except Neo4jError:
        raise