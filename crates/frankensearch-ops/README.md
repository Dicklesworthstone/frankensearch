# frankensearch-ops

Experimental terminal console for inspecting frankensearch telemetry.

## Overview

The console displays a fixed sample fleet in demo mode. In database mode it
reads instance heartbeats and metrics from a local FrankenSQLite ops database.
A fresh database starts empty. No shipped frankensearch component feeds it
live telemetry. To display your own instances, you need a producer that
writes compatible records. The crate includes a simulator for testing.

```text
+-------------------------------------------+
| frankensearch-ops (this crate)            |
|   OpsApp, screens, discovery, simulator   |
+-------------------------------------------+
| frankensearch-tui (shared framework)      |
|   Screen, ScreenRegistry, AppShell, ...   |
+-------------------------------------------+
| FrankenTUI (ftui-*)                       |
+-------------------------------------------+
```

## Key Types

### Application

- `OpsApp` - assembles the screens and handles refresh, input and rendering
- `AppState` - shared state for the fleet snapshot and control-plane metrics

### Data Sources

- `DataSource` - trait for pluggable telemetry data providers
- `StorageDataSource` - reads snapshots and metrics from the ops database
- `MockDataSource` - mock data source for testing and demo mode

### Discovery

- `DiscoveryEngine` - combines sightings from supplied discovery sources
- `DiscoveredInstance` / `InstanceSighting` - instance discovery records
- `DiscoveryConfig` / `DiscoverySource` - discovery configuration and source types
- `StaticDiscoverySource` - static list of known instances

### Storage

- `OpsStorage` / `OpsStorageConfig` - ops telemetry database management
- `SloHealth` / `SloMaterializationConfig` - SLO tracking and materialization
- `AnomalyMaterializationSnapshot` - anomaly detection snapshots

### Screens

- `ScreenCategory` - Fleet, Search, Index, Resource, Analytics and Settings
- Screens for fleet overview, search metrics, index health, and resource monitoring

### Instance Lifecycle

- `ProjectLifecycleTracker` - tracks instance lifecycle transitions
- `InstanceAttribution` / `InstanceLifecycle` - instance metadata and lifecycle state
- `ControlPlaneHealth` / `ControlPlaneMetrics` - control plane health aggregation

### Simulation

- `TelemetrySimulator` / `TelemetrySimulatorConfig` - generates realistic telemetry data
- `SimulatedProject` / `SimulatedSearchEvent` - simulated project and event models
- `WorkloadProfile` - configurable workload simulation profiles

### Preferences and Theming

- `DisplayPreferences` / `ContrastMode` / `MotionPreference` - accessibility preferences
- `SemanticPalette` / `ThemeVariant` - semantic color palette and theme variants
- `ViewPreset` / `Density` - view presets and compact, normal or expanded layouts

### Accessibility

- `FrameQualityTracker` - monitors frame rendering performance
- `KeyboardParityAudit` - checks action coverage for keyboard users

## Usage

### Inspect the data sources

This executable example checks the demo fleet and a fresh in-memory database
without opening a terminal. In an edition 2024 Cargo binary, use this
dependency in `Cargo.toml` and the Rust code in `src/main.rs`. No optional
features are required.

```toml
[dependencies]
frankensearch-ops = "=0.5.0"
```

```rust
use frankensearch_ops::{DataSource, MockDataSource, OpsStorage, StorageDataSource};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sample = MockDataSource::sample().fleet_snapshot();
    assert_eq!(sample.instance_count(), 3);
    assert_eq!(sample.healthy_count(), 2);

    let storage = OpsStorage::open_in_memory()?;
    let database = StorageDataSource::new(storage);
    assert_eq!(database.fleet_snapshot().instance_count(), 0);
    Ok(())
}
```

Run `cargo run` to check both snapshots.

### Run the interactive demo

Run this command from the workspace root in an interactive terminal.
The signed `fsfs` binary distribution does not include this console.

```bash
cargo run --locked -p frankensearch-ops -- --demo
```

The sample shows three instances, two healthy and one stale. Press `Esc` to
dismiss the opening **Control Plane Degraded** alert. From the fleet overview,
press `q` to quit. While the alert is open, it captures keyboard input.

The `--demo` flag or `FRANKENSEARCH_OPS_DEMO=1` selects the sample data and
ignores the database path. With demo mode off, `--db-path` takes precedence
over `FRANKENSEARCH_OPS_DB_PATH`. The default is `frankensearch-ops.db` in
the working directory. Use a dedicated ops database, since opening the file
initializes the ops schema.

## Dependency Graph Position

```text
frankensearch-core
  ^
  |
frankensearch-tui
  ^
  |
frankensearch-ops (library and binary)
```

No other workspace crate depends on `frankensearch-ops`.

## License

MIT License with the OpenAI/Anthropic Rider. See [LICENSE](../../LICENSE).
