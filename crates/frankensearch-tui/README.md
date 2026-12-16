# frankensearch-tui

Shared TUI framework for frankensearch products.

## Overview

The `fsfs` terminal interface and the experimental `frankensearch-ops`
console share these navigation, input, theme and accessibility primitives.
Applications supply their own screens, terminal backend and event loop.
The shell renders into a FrankenTUI frame.

```text
+-------------------------------------------+
| Product crates (fsfs, ops)                |
|   product-specific screens + data sources |
+-------------------------------------------+
| frankensearch-tui (this crate)            |
|   Screen, AppShell, Keymap, Theme, ...    |
+-------------------------------------------+
| FrankenTUI (ftui-*)                       |
+-------------------------------------------+
```

## Key Types

### Screen System

- `Screen` - trait that product screens implement for rendering and input handling
- `ScreenId` - typed screen identifier
- `ScreenRegistry` - registry of available screens for navigation
- `ScreenContext` - context passed to screens during rendering

### Application Shell

- `AppShell` - top-level app shell managing navigation, overlays, input dispatch and rendering
- `ShellConfig` - title, theme, status bar and breadcrumb visibility
- `StatusLine` - status bar content model

### Input and Keybindings

- `InputEvent` - unified input event (key, mouse, resize)
- `KeyAction` / `KeyBinding` - key action definitions and bindings
- `Keymap` - configurable keymap with serialization support

### Command Palette

- `CommandPalette` - fuzzy-searchable command palette overlay
- `Action` / `ActionCategory` - palette action definitions and groupings
- `PaletteState` - current palette filter and selection state

### Overlay System

- `OverlayManager` - manages modal overlays (help, alerts, confirmations)
- `OverlayKind` / `OverlayRequest` - overlay type and request model

### Theming

- `Theme` / `ThemePreset` - theme definitions with dark/light presets
- `ColorScheme` - semantic color assignments

### Accessibility

- `FocusManager` / `FocusDirection` - keyboard focus traversal
- `SemanticRole` - semantic annotations for screen regions

### Frame Budget

- `FrameBudget` / `FrameMetrics` - frame timing and detection of budget overruns
- `FramePipelineTimer` - per-phase frame timing
- `CachedLayout` / `CachedTabState` - layout caching for render optimization

### Replay and Determinism

- `ReplayRecorder` / `ReplayPlayer` - input recording and deterministic replay
- `Clock` / `WallClock` / `TickClock` - clock abstraction for deterministic testing
- `DeterministicSeed` - seeded RNG for reproducible behavior

### Evidence

- `EvidenceSink` / `EvidenceEnvelope` - JSONL evidence emission with redaction
- `EvidenceEvent` / `EvidenceSeverity` - structured evidence events

### Terminal

- `TerminalState` / `TerminalMode` - terminal mode detection and state
- `TerminalEvent` - terminal lifecycle events (resize, reconnect)

## Usage

This executable example registers a screen, selects it and checks one cell
in an offscreen frame. It runs without a terminal. In an edition 2024 Cargo
binary, use these dependencies in `Cargo.toml` and the Rust code in
`src/main.rs`. The `Screen` trait uses `ftui-render` directly. No optional
features are required.

```toml
[dependencies]
frankensearch-tui = "=0.5.0"
ftui-render = "=0.9.0"
```

```rust
use std::any::Any;
use frankensearch_tui::{
    AppShell, InputEvent, Screen, ScreenContext, ScreenId, ShellConfig, screen::ScreenAction,
};
use ftui_render::{cell::Cell, frame::Frame, grapheme_pool::GraphemePool};

struct Results(ScreenId);

impl Screen for Results {
    fn id(&self) -> &ScreenId { &self.0 }
    fn title(&self) -> &str { "Results" }
    fn as_any(&self) -> &dyn Any { self }
    fn as_any_mut(&mut self) -> &mut dyn Any { self }

    fn render(&self, frame: &mut Frame<'_>, _ctx: &ScreenContext) {
        frame.buffer.set(0, 0, Cell::from_char('R'));
    }

    fn handle_input(&mut self, _event: &InputEvent, _ctx: &ScreenContext) -> ScreenAction {
        ScreenAction::Ignored
    }
}

fn main() {
    let mut shell = AppShell::new(ShellConfig::default());
    let id = ScreenId::new("demo.results");
    shell.registry.register(Box::new(Results(id.clone())));
    shell.navigate_to(&id);

    let mut pool = GraphemePool::new();
    let mut frame = Frame::new(80, 24, &mut pool);
    shell.render(&mut frame);
    let cell = frame.buffer.get(0, 0).expect("top-left cell");
    assert_eq!(cell.content.as_char(), Some('R'));
}
```

Run `cargo run` to check the frame. In an interactive application, pass
events to `shell.handle_input` and present each rendered frame through your
terminal backend.

## Dependency Graph Position

```text
frankensearch-core
  ^
  |
frankensearch-tui
  ^
  |-- frankensearch-fsfs
  |-- frankensearch-ops
```

## License

MIT License with the OpenAI/Anthropic Rider. See [LICENSE](../../LICENSE).
