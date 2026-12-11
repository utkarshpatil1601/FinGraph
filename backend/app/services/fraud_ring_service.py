from typing import Any

from neo4j.exceptions import Neo4jError

from app.services.neo4j_graph_service import _driver


RING_CANDIDATE_QUERY = """
CALL () {
    MATCH (account:Account)-[:USES_DEVICE]->(entity:Device)
    WITH entity, collect(DISTINCT account.id) AS account_refs
    WHERE size(account_refs) >= $min_accounts
    RETURN 'DEVICE' AS shared_entity_type,
        entity.id AS shared_entity_ref,
        account_refs

    UNION ALL

    MATCH (account:Account)-[:USES_IP]->(entity:IP)
    WITH entity, collect(DISTINCT account.id) AS account_refs
    WHERE size(account_refs) >= $min_accounts
    RETURN 'IP' AS shared_entity_type,
        entity.id AS shared_entity_ref,
        account_refs
}

CALL (account_refs) {
    MATCH (source:Account)-[transfer:CONNECTED_TO]->(target:Account)
    WHERE source.id IN account_refs
        AND target.id IN account_refs
    RETURN count(DISTINCT transfer) AS internal_transfer_count,
        coalesce(sum(transfer.amount), 0.0) AS internal_transfer_volume,
        min(transfer.step) AS first_transfer_step,
        max(transfer.step) AS last_transfer_step
}

WITH shared_entity_type,
    shared_entity_ref,
    account_refs,
    size(account_refs) AS account_count,
    internal_transfer_count,
    internal_transfer_volume,
    first_transfer_step,
    last_transfer_step
WHERE internal_transfer_count >= $min_internal_transfers

WITH shared_entity_type,
    shared_entity_ref,
    account_refs,
    account_count,
    internal_transfer_count,
    internal_transfer_volume,
    first_transfer_step,
    last_transfer_step,
    20 * CASE WHEN account_count > 5 THEN 4 ELSE account_count - 1 END
        + 10 * CASE WHEN internal_transfer_count > 4 THEN 4 ELSE internal_transfer_count END
        AS raw_signal_score

RETURN shared_entity_type,
    shared_entity_ref,
    account_refs,
    account_count,
    internal_transfer_count,
    internal_transfer_volume,
    first_transfer_step,
    last_transfer_step,
    toInteger(CASE WHEN raw_signal_score > 100 THEN 100 ELSE raw_signal_score END)
        AS signal_score
ORDER BY signal_score DESC,
    internal_transfer_count DESC,
    account_count DESC,
    shared_entity_type,
    shared_entity_ref
LIMIT $limit
"""


SCORING_NOTE = (
    "Heuristic signal score (0-100), not a fraud probability: 20 points per "
    "additional connected account (up to 4), plus 10 per internal transfer "
    "(up to 4), capped at 100. Candidates are grouped by a shared Device or IP. "
    "PaySim fraud labels are not queried or used."
)


def get_fraud_ring_candidates(
    limit: int = 50,
    min_accounts: int = 2,
    min_internal_transfers: int = 0,
) -> dict[str, Any]:
    if limit < 1 or limit > 100:
        raise ValueError("limit must be between 1 and 100")
    if min_accounts < 2 or min_accounts > 20:
        raise ValueError("min_accounts must be between 2 and 20")
    if min_internal_transfers < 0 or min_internal_transfers > 1000:
        raise ValueError("min_internal_transfers must be between 0 and 1000")

    driver = _driver()
    try:
        with driver.session() as session:
            records = session.run(
                RING_CANDIDATE_QUERY,
                limit=limit,
                min_accounts=min_accounts,
                min_internal_transfers=min_internal_transfers,
            )
            candidates = []
            for record in records:
                shared_entity_type = record["shared_entity_type"]
                shared_entity_ref = str(record["shared_entity_ref"])
                account_refs = sorted(str(value) for value in record["account_refs"])
                internal_transfer_count = int(record["internal_transfer_count"])
                signals = [
                    f"{len(account_refs)} accounts share this {shared_entity_type.lower()}"
                ]
                if internal_transfer_count:
                    signals.append(
                        f"{internal_transfer_count} transfers occurred within the candidate group"
                    )
                candidates.append({
                    "candidate_id": f"{shared_entity_type}:{shared_entity_ref}",
                    "shared_entity_type": shared_entity_type,
                    "shared_entity_ref": shared_entity_ref,
                    "account_refs": account_refs,
                    "account_count": int(record["account_count"]),
                    "internal_transfer_count": internal_transfer_count,
                    "internal_transfer_volume": float(record["internal_transfer_volume"] or 0.0),
                    "first_transfer_step": record["first_transfer_step"],
                    "last_transfer_step": record["last_transfer_step"],
                    "signal_score": int(record["signal_score"]),
                    "signals": signals,
                })

        return {
            "candidates": candidates,
            "returned_count": len(candidates),
            "min_accounts": min_accounts,
            "min_internal_transfers": min_internal_transfers,
            "scoring_note": SCORING_NOTE,
            "uses_fraud_labels": False,
        }
    except Neo4jError:
        raise