# Environment Commands

Each environment has its own command directory. Commands are Python scripts that
control the G1 robot within a specific environment.

## Directory Structure
```
commands/
  kitchen/        # Commands for kitchen environment
  tabletop/       # Commands for tabletop environment
  livingroom/     # Commands for living room environment
```

## Writing a Command

Each command is a Python file that exports a `run(model, data)` function.
The function receives the MuJoCo model and data objects and can control
the robot by setting actuator values via `data.ctrl`.

Example (`commands/kitchen/grab_bottle.py`):
```python
"""Reach toward the water bottle on the table."""

DESCRIPTION = "Move arms toward the water bottle"

def run(model, data):
    # Your control logic here
    # Access robot joints via data.ctrl[:]
    # Access object positions via data.qpos[:]
    pass
```

## Running Commands

```bash
sim kitchen                    # Launch kitchen (no command)
sim kitchen grab_bottle        # Launch kitchen and run grab_bottle command
sim kitchen --list             # List available commands for kitchen
```
