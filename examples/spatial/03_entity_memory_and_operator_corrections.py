#!/usr/bin/env python3
"""Example 03: Entity Memory, Search, Rename, Merge, and Split Operations.

Phase 23 Public API Example.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from spaceteknopolivision.spatial.contracts import EntityId, IdentityStatus, EntityRecord
from spaceteknopolivision.spatial.entities import EntityStore, ViewDescriptor
from spaceteknopolivision.spatial.operator import EntityOperator
import numpy as np


def main() -> None:
    print("[STV Example 03] Running Entity Memory & Operator Disambiguation...")

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "entities.db"
        store = EntityStore(str(db_path))

        # Register two provisional entities
        e1 = store.register_entity(
            EntityRecord(
                entity_id=EntityId("entity_mug_1"),
                canonical_label="ceramic_mug",
                identity_status=IdentityStatus.PROVISIONAL,
            )
        )

        e2 = store.register_entity(
            EntityRecord(
                entity_id=EntityId("entity_mug_2"),
                canonical_label="cup",
                identity_status=IdentityStatus.PROVISIONAL,
            )
        )

        # Add view descriptor to e1
        store.add_view(
            ViewDescriptor(
                descriptor_id="1",
                entity_id=EntityId("entity_mug_1"),
                features=np.array([0.1] * 128, dtype=np.float32),
                timestamp_ns=1000,
                quality_score=0.9,
            )
        )
        store.add_view(
            ViewDescriptor(
                descriptor_id="2",
                entity_id=EntityId("entity_mug_1"),
                features=np.array([0.2] * 128, dtype=np.float32),
                timestamp_ns=2000,
                quality_score=0.85,
            )
        )

        # Initialize high-level operator
        op = EntityOperator(store)

        # 1. Search entities
        results = op.search(query="mug")
        print(f"Search 'mug' returned {len(results)} matches.")
        assert len(results) >= 1

        # 2. Operator Rename
        renamed = op.rename_entity(
            entity_id="entity_mug_1",
            new_name="Blue Coffee Mug",
            operator="lead_operator",
        )
        print(f"Renamed entity_mug_1 -> {renamed.canonical_label}")
        assert renamed.canonical_label == "Blue Coffee Mug"

        # 3. Operator Merge: merge entity_mug_2 into entity_mug_1
        merged = op.merge_entities(
            source_id="entity_mug_2",
            target_id="entity_mug_1",
            operator="lead_operator",
            notes="Confirmed same physical mug from alternate angle",
        )
        print(f"Merged entity_mug_2 into -> {merged.entity_id}")
        assert str(merged.entity_id) == "entity_mug_1"

        # 4. Operator Split: split view 2 into a distinct entity
        orig_rec, new_rec = op.split_entity(
            source_id="entity_mug_1",
            view_ids_to_detach=["2"],
            new_label="Small Espresso Cup",
            operator="lead_operator",
        )
        print(f"Split view 2 into new entity: {new_rec.entity_id} ('{new_rec.canonical_label}')")
        assert new_rec.canonical_label == "Small Espresso Cup"

        # 5. Check audit history
        audit = op.get_audit_history()
        print(f"Total audit history entries logged: {len(audit)}")
        assert len(audit) >= 3
        store.close()

    print("[STV Example 03] Successfully completed!")


if __name__ == "__main__":
    main()
