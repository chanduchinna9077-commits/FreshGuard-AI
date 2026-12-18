
"""
FreshGuard AI
Phase 5 - Inventory Service

Responsibilities:
- Evaluate shelf-life predictions.
- Evaluate spoilage risk.
- Consider environmental anomalies.
- Assign inventory priorities.
- Recommend human-review actions.
"""

import logging


logger = logging.getLogger("freshguard.inventory_service")


URGENT_SHELF_LIFE_DAYS = 1.0
HIGH_PRIORITY_SHELF_LIFE_DAYS = 3.0


class InventoryService:
    """Generate inventory priorities and recommendations."""

    def determine_inventory_decision(
        self,
        shelf_life,
        spoilage_risk,
        anomaly,
    ):
        """Determine inventory priority and recommended action."""

        if (
            shelf_life <= URGENT_SHELF_LIFE_DAYS
            and spoilage_risk == "High"
        ):
            priority = "Critical"

            action = (
                "Urgent quality inspection; verify product condition "
                "and review inventory disposition under applicable policy."
            )

        elif (
            spoilage_risk == "High"
            and anomaly == 1
        ):
            priority = "Critical"

            action = (
                "Inspect product and storage conditions immediately; "
                "review affected batch records."
            )

        elif shelf_life <= URGENT_SHELF_LIFE_DAYS:
            priority = "High"

            action = (
                "Prioritize physical quality inspection."
            )

        elif spoilage_risk == "High":
            priority = "High"

            action = (
                "Prioritize product quality inspection."
            )

        elif anomaly == 1:
            priority = "High"

            action = (
                "Inspect storage conditions and verify affected inventory."
            )

        elif (
            shelf_life <= HIGH_PRIORITY_SHELF_LIFE_DAYS
            or spoilage_risk == "Medium"
        ):
            priority = "Medium"

            action = (
                "Schedule a quality check and monitor the batch."
            )

        else:
            priority = "Low"

            action = (
                "Continue routine monitoring and normal inventory review."
            )

        return priority, action

    def enrich_predictions(self, predictions):
        """Add inventory decisions to unified ML predictions."""

        enriched_predictions = []

        for prediction in predictions:

            priority, action = self.determine_inventory_decision(
                shelf_life=prediction[
                    "predicted_remaining_shelf_life_days"
                ],
                spoilage_risk=prediction[
                    "predicted_spoilage_risk"
                ],
                anomaly=prediction[
                    "predicted_environmental_anomaly"
                ],
            )

            enriched_prediction = {
                **prediction,
                "inventory_priority": priority,
                "recommended_action": action,
                "decision_status": "Requires Human Review",
            }

            enriched_predictions.append(
                enriched_prediction
            )

        logger.info(
            "Inventory decisions generated for %d records.",
            len(enriched_predictions),
        )

        return enriched_predictions


# Shared inventory service instance
inventory_service = InventoryService()
