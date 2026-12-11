from typing import Any

from neo4j.exceptions import Neo4jError

from app.services.neo4j_graph_service import _driver


MONEY_FLOW_QUERY = """
MATCH path=(origin:Account {id: $account_ref})-[:CONNECTED_TO*1..4]->(destination:Account)
WITH path, nodes(path) AS accounts, relationships(path) AS transfers
WHERE length(path) <= $max_hops
    AND all(account IN accounts WHERE single(other IN accounts WHERE other = account))
    AND all(transfer IN transfers WHERE coalesce(transfer.amount, 0.0) >= $min_transfer_amount)
    AND all(i IN range(0, size(transfers) - 2)
        WHERE transfers[i].step <= transfers[i + 1].step
            AND transfers[i + 1].step - transfers[i].step <= $max_step_gap)
WITH path,
    accounts,
    transfers,
    reduce(total = 0.0, transfer IN transfers | total + coalesce(transfer.amount, 0.0)) AS total_amount,
    CASE WHEN size(transfers) <= 1 THEN 0
        ELSE reduce(max_gap = 0, i IN range(0, size(transfers) - 2) |
            CASE WHEN transfers[i + 1].step - transfers[i].step > max_gap
                THEN transfers[i + 1].step - transfers[i].step ELSE max_gap END)
    END AS max_step_gap
RETURN [account IN accounts | account.id] AS account_refs,
    [i IN range(0, size(transfers) - 1) | {
        transaction_ref: transfers[i].transaction_id,
        source_account: accounts[i].id,
        target_account: accounts[i + 1].id,
        amount: transfers[i].amount,
        step: transfers[i].step
    }] AS transfer_rows,
    size(transfers) AS hop_count,
    total_amount,
    transfers[0].step AS first_step,
    transfers[-1].step AS last_step,
    max_step_gap
ORDER BY hop_count DESC, total_amount DESC, first_step ASC
LIMIT $fetch_limit
"""


MONEY_FLOW_NOTE = (
    "Paths follow recorded CONNECTED_TO transfers in nondecreasing PaySim steps. "
    "This traces transaction structure; it does not determine that funds were "
    "laundered or that an account is fraudulent."
)


def get_money_flows(
    account_ref: str,
    max_hops: int = 3,
    max_step_gap: int = 24,
    min_transfer_amount: float = 0.0,
    limit: int = 20,
) -> dict[str, Any] | None:
    if not 1 <= max_hops <= 4:
        raise ValueError("max_hops must be between 1 and 4")
    if not 0 <= max_step_gap <= 741:
        raise ValueError("max_step_gap must be between 0 and 741")
    if min_transfer_amount < 0:
        raise ValueError("min_transfer_amount must not be negative")
    if not 1 <= limit <= 50:
        raise ValueError("limit must be between 1 and 50")

    driver = _driver()
    try:
        with driver.session() as session:
            account_exists = session.run(
                "MATCH (account:Account {id: $account_ref}) RETURN account.id AS id",
                account_ref=account_ref,
            ).single()
            if account_exists is None:
                return None

            records = list(session.run(
                MONEY_FLOW_QUERY,
                account_ref=account_ref,
                max_hops=max_hops,
                max_step_gap=max_step_gap,
                min_transfer_amount=min_transfer_amount,
                fetch_limit=limit + 1,
            ))

        truncated = len(records) > limit
        paths = []
        for record in records[:limit]:
            transfer_rows = [dict(transfer) for transfer in record["transfer_rows"]]
            steps = [int(transfer["step"]) for transfer in transfer_rows]
            paths.append({
                "account_refs": list(record["account_refs"]),
                "transfers": transfer_rows,
                "hop_count": int(record["hop_count"]),
                "total_amount": float(record["total_amount"]),
                "first_step": int(record["first_step"]),
                "last_step": int(record["last_step"]),
                "max_step_gap": int(record["max_step_gap"]),
            })

        return {
            "origin_account": account_ref,
            "max_hops": max_hops,
            "max_step_gap": max_step_gap,
            "min_transfer_amount": min_transfer_amount,
            "paths": paths,
            "returned_path_count": len(paths),
            "truncated": truncated,
            "note": MONEY_FLOW_NOTE,
        }
    except Neo4jError:
        raise