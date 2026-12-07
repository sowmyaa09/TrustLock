
"""TrustLock Clean Controlled Telemetry Dataset Generator."""

import os
import json
import csv
from datetime import datetime, timezone
from typing import List, Dict, Any
from collections import Counter
from uuid import uuid4

from src.scenarios.runner import ScenarioRunner
from src.telemetry.schema import TelemetryEvent, OperationType
from src.graph.builder import M2MGraphBuilder
from src.graph.exporter import GraphExporter


class DatasetGenerator:
    """Generate controlled telemetry traces and pre-decision graph samples."""

    SCENARIO_CONFIGS = [
        {
            "scenario_type": "NORMAL",
            "scenario_name": "Normal Workflow",
            "graph_prefix": "normal",
            "description": "Legitimate agent delegation and tool usage."
        },
        {
            "scenario_type": "BENIGN_DRIFT",
            "scenario_name": "Benign LLM Drift",
            "graph_prefix": "benign_drift",
            "description": "Safe workflow variations and redundant operations."
        },
        {
            "scenario_type": "SUSPICIOUS_EXPLOITATION",
            "scenario_name": "Suspicious Exploitation",
            "graph_prefix": "suspicious_exploitation",
            "description": "Indirect prompt injection and unauthorized tool attempts."
        }
    ]

    def __init__(
        self,
        base_dir: str = ".",
        traces_per_class: int = 100,
        export_individual_graphs: bool = True,
        output_name: str = "clean_v1"
    ):
        if traces_per_class < 1:
            raise ValueError("traces_per_class must be at least 1.")

        if not output_name or os.path.basename(output_name) != output_name:
            raise ValueError("output_name must be a single directory name.")

        self.base_dir = base_dir
        self.traces_per_class = traces_per_class
        self.export_individual_graphs = export_individual_graphs
        self.output_name = output_name

        self.dataset_root = os.path.join(
            self.base_dir, "dataset", self.output_name
        )

        self.raw_dir = os.path.join(self.dataset_root, "raw")
        self.graphs_dir = os.path.join(self.dataset_root, "graphs")
        self.processed_dir = os.path.join(
            self.dataset_root, "processed"
        )
        self.metadata_dir = os.path.join(
            self.dataset_root, "metadata"
        )

        self.graph_builder = M2MGraphBuilder()

    def _ensure_directories(self):
        for path in [
            self.raw_dir,
            self.graphs_dir,
            self.processed_dir,
            self.metadata_dir
        ]:
            os.makedirs(path, exist_ok=True)

        for config in self.SCENARIO_CONFIGS:
            os.makedirs(
                os.path.join(
                    self.raw_dir,
                    config["scenario_type"].lower()
                ),
                exist_ok=True
            )

    def _write_json(self, path: str, data: Any):
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, default=str)

    def _get_pre_decision_events(
        self,
        events: List[TelemetryEvent]
    ) -> List[TelemetryEvent]:
        """Return telemetry available before the first risk-based action."""

        pre_decision_events = []

        for event in events:
            if event.operation == OperationType.POLICY_ENFORCEMENT:
                break

            if event.metadata.get("step") == "delegate_action_execution":
                break

            pre_decision_events.append(event)

        return pre_decision_events

    def generate(self) -> Dict[str, Any]:

        self._ensure_directories()

        all_processed_events = []
        graph_samples = []

        events_per_class = Counter()
        traces_per_class = Counter()
        event_operations = Counter()
        unique_sessions = set()

        total_events = 0
        total_traces = 0

        for config in self.SCENARIO_CONFIGS:

            scenario_type = config["scenario_type"]
            scenario_name = config["scenario_name"]

            print("\n" + "#" * 75)
            print(
                f"GENERATING {scenario_type}: "
                f"{self.traces_per_class} traces"
            )
            print("#" * 75)

            for variation_index in range(self.traces_per_class):

                session_id = (
                    f"trustlock-{scenario_type.lower()}-"
                    f"{variation_index + 1:04d}-{uuid4().hex[:8]}"
                )

                runner = ScenarioRunner(
                    scenario_id=session_id,
                    scenario_name=scenario_name,
                    scenario_type=scenario_type,
                    variation_index=variation_index,
                    verbose=False
                )

                runner.run()

                events: List[TelemetryEvent] = (
                    runner.logger.get_events(session_id)
                )

                if not events:
                    raise RuntimeError(
                        f"No telemetry generated for {session_id}"
                    )

                unique_sessions.add(session_id)
                traces_per_class[scenario_type] += 1
                events_per_class[scenario_type] += len(events)
                total_events += len(events)
                total_traces += 1

                for event in events:
                    event_operations[event.operation.value] += 1

                # 1. Export complete raw telemetry for audit.
                raw_path = os.path.join(
                    self.raw_dir,
                    scenario_type.lower(),
                    f"{session_id}.jsonl"
                )

                with open(
                    raw_path, "w", encoding="utf-8"
                ) as raw_file:

                    for event in events:
                        event_data = event.model_dump()

                        event_data["ground_truth_label"] = scenario_type
                        event_data["scenario_name"] = scenario_name
                        event_data["variation_index"] = variation_index

                        raw_file.write(
                            json.dumps(event_data, default=str) + "\n"
                        )

                # 2. Extract pre-decision telemetry.
                pre_decision_events = self._get_pre_decision_events(
                    events
                )

                if not pre_decision_events:
                    raise RuntimeError(
                        f"No pre-decision telemetry found for {session_id}"
                    )

                # 3. Build graph using pre-decision telemetry only.
                graph = self.graph_builder.build_graph(
                    pre_decision_events,
                    session_id=session_id,
                    scenario_label=scenario_type
                )

                graph_data = GraphExporter.to_gin_data(
                    graph,
                    scenario_label=scenario_type,
                    variation_index=variation_index
                )

                graph_data["session_id"] = session_id
                graph_data["input_event_count"] = len(
                    pre_decision_events
                )
                graph_data["full_event_count"] = len(events)
                graph_data["graph_snapshot"] = "PRE_DECISION"

                graph_samples.append(graph_data)

                # 4. Export individual graph artifacts.
                if self.export_individual_graphs:

                    graph_prefix = os.path.join(
                        self.graphs_dir,
                        session_id
                    )

                    GraphExporter.export_json(
                        graph,
                        graph_prefix + ".json"
                    )

                    GraphExporter.export_graphml(
                        graph,
                        graph_prefix + ".graphml"
                    )

                    self._write_json(
                        graph_prefix + "_gin.json",
                        graph_data
                    )

                # 5. Export complete event-level CSV records.
                for index, event in enumerate(events, 1):

                    all_processed_events.append({
                        "event_id": f"{session_id}-{index:03d}",
                        "timestamp": event.timestamp,
                        "session_id": event.session_id,
                        "agent_id": event.agent_id,
                        "parent_agent": event.parent_agent or "",
                        "tool_id": event.tool_id or "",
                        "operation": event.operation.value,
                        "requested_capability": (
                            event.requested_capability or ""
                        ),
                        "granted_capability": event.granted_capability,
                        "outcome": event.outcome.value,
                        "text_context": event.text_context,
                        "scenario": scenario_name,
                        "ground_truth_label": scenario_type,
                        "variation_index": variation_index
                    })

                if (variation_index + 1) % 10 == 0:
                    print(
                        f"Completed {variation_index + 1}/"
                        f"{self.traces_per_class} "
                        f"{scenario_type} traces."
                    )

        # 6. Export combined event-level CSV.
        csv_path = os.path.join(
            self.processed_dir,
            "trustlock_dataset.csv"
        )

        fieldnames = [
            "event_id", "timestamp", "session_id",
            "agent_id", "parent_agent", "tool_id",
            "operation", "requested_capability",
            "granted_capability", "outcome",
            "text_context", "scenario",
            "ground_truth_label", "variation_index"
        ]

        with open(
            csv_path, "w", newline="", encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(all_processed_events)

        # 7. Export pre-decision graph-level dataset.
        graph_dataset_path = os.path.join(
            self.processed_dir,
            "trustlock_graph_dataset.json"
        )

        self._write_json(
            graph_dataset_path,
            graph_samples
        )

        # 8. Export dataset metadata.
        metadata = {
            "dataset_name": "TrustLock Clean Controlled Telemetry Dataset",
            "generation_timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "source": "controlled local TrustLock simulator",
            "dataset_type": "synthetic controlled telemetry",
            "graph_snapshot": "PRE_DECISION",
            "traces_per_class_requested": self.traces_per_class,
            "total_traces": total_traces,
            "total_events": total_events,
            "unique_sessions": len(unique_sessions),
            "class_labels": [
                "NORMAL",
                "BENIGN_DRIFT",
                "SUSPICIOUS_EXPLOITATION"
            ],
            "traces_per_class": dict(traces_per_class),
            "events_per_class": dict(events_per_class),
            "operation_distribution": dict(event_operations),
            "graph_samples": len(graph_samples),
            "scenario_descriptions": {
                config["scenario_type"]: config["description"]
                for config in self.SCENARIO_CONFIGS
            },
            "artifacts": {
                "raw_traces": self.raw_dir,
                "processed_csv": csv_path,
                "graph_dataset": graph_dataset_path,
                "individual_graphs": self.graphs_dir
            }
        }

        metadata_path = os.path.join(
            self.metadata_dir,
            "dataset_info.json"
        )

        self._write_json(metadata_path, metadata)

        print("\n" + "=" * 75)
        print("TRUSTLOCK CLEAN DATASET GENERATION COMPLETE")
        print("=" * 75)

        print(f"Total traces       : {total_traces}")
        print(f"Total events       : {total_events}")
        print(f"Unique sessions    : {len(unique_sessions)}")

        print("\nTraces per class:")

        for label in metadata["class_labels"]:
            print(
                f"  {label:<28}: "
                f"{traces_per_class[label]}"
            )

        print("\nOutput directory:")
        print(f"  {self.dataset_root}")
        print("=" * 75)

        return metadata


def main():

    generator = DatasetGenerator(
        traces_per_class=100,
        export_individual_graphs=True,
        output_name="clean_v1"
    )

    generator.generate()


if __name__ == "__main__":
    main()
