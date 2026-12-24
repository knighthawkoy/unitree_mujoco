# Unitree G1 in MuJoCo: practice rooms for a humanoid robot

<p align="center">
  <img src="doc/environments/kitchen.jpg" width="80%" alt="Unitree G1 robot with hands standing in a simulated kitchen beside a table with a bottle, mug and plate">
</p>

This project gives the Unitree G1 humanoid robot a set of everyday rooms to practice in, all inside the MuJoCo physics simulator. The idea is simple: teach and test a robot in simulation first, where nothing breaks, and then move what it learned onto the real robot.

Our team used this setup to go from vision training to real-world robot use. We recorded visual data with Meta glasses, trained the robot in simulation, and then transferred it to the real G1. My part was building the training environments and a virtual model of the whole robot, including its hands, that moves with real physics.

The project is built on top of Unitree's open-source [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) simulator.

## The rooms

Each room is a MuJoCo scene with furniture the robot can bump into and objects it can push, grab and move.

| | |
|:---:|:---:|
| <img src="doc/environments/kitchen.jpg" alt="Kitchen scene"> | <img src="doc/environments/tabletop.jpg" alt="Tabletop scene"> |
| **Kitchen**: counter, sink, fridge and a table with a water bottle, mug and plate. Uses the G1 with hands. | **Tabletop**: a work table with a bottle, soda can, box, tennis ball and cup, plus a side table. |
| <img src="doc/environments/livingroom.jpg" alt="Living room scene"> | <img src="doc/environments/piano.jpg" alt="Piano scene"> |
| **Living room**: couch, coffee table, TV and bookshelf, with a cushion, remote, glass and book. | **Piano**: an upright piano with two octaves of keys you can press (C4 to B5). Uses the G1 with hands. |

## What I added

- **Four rooms** (`environments/scene_*.xml`): kitchen, tabletop, living room and piano.
- **A G1 that stays standing**: a balance controller adjusts the ankles to keep the robot upright, so you can focus on what its arms and hands are doing.
- **A grab-the-bottle task**: in the kitchen, the robot reaches over the water bottle, lowers its hand around it, grips it and lifts it off the table (see below).
- **A simple `sim` command**: one command opens any room, with a small prompt for running tasks, resetting the robot and checking its state.
- **An easy way to add tasks**: each room has its own folder of task scripts, and a new script there becomes a new command.

## Grabbing the bottle

<p align="center">
  <img src="doc/environments/kitchen_grab.jpg" width="75%" alt="The G1 robot holding the water bottle up above the kitchen table with its right hand">
</p>

Run `./sim kitchen grab_bottle` and the robot picks up the water bottle in six steps:

1. **Raise** its right hand above the table.
2. **Move over** the bottle.
3. **Lower** its hand straight down, so the bottle ends up between the palm, thumb and fingers.
4. **Grip** the bottle by closing its fingers.
5. **Lift** it about 10 cm.
6. **Hold** it there.

For each point along the way, inverse kinematics works out the seven arm joint angles that put the wrist in the right spot while keeping the fingers pointing forward. A little gravity compensation keeps the arm from sagging below those targets.

## How it works

```
 sim kitchen            ->  opens the kitchen scene in MuJoCo
       |
 load_env.py            ->  loads the room + the G1 model, starts the balance controller
       |
 sim:kitchen> run grab_bottle
       |
 commands/kitchen/grab_bottle.py  ->  plans the reach and closes the hand
```

## Try it

You'll need Python 3 and MuJoCo (`pip install mujoco numpy`). From the repo folder:

```bash
./sim                      # list the rooms
./sim kitchen              # open the kitchen
./sim kitchen --list       # see the tasks for the kitchen
./sim kitchen grab_bottle  # open the kitchen and run a task right away
```

Inside a room you get a small prompt:

```
sim:kitchen> list          # tasks for this room
sim:kitchen> run <task>    # run a task
sim:kitchen> stop          # stop the current task
sim:kitchen> reset         # put the robot back at the start
sim:kitchen> status        # robot position and joint state
sim:kitchen> quit
```

### Adding your own task

Drop a Python file into `environments/commands/<room>/`:

```python
# environments/commands/kitchen/wave.py
DESCRIPTION = "Wave hello"

def run(model, data):
    # data.ctrl[:]   -> set motor targets
    # data.qpos[7:]  -> robot joints, then the room's objects
    ...
```

Then run it with `./sim kitchen wave`.

Tip: to type just `sim` from any folder, link it onto your PATH, for example `ln -s "$PWD/sim" /usr/local/bin/sim`.

## Folder guide

| Folder | What's inside |
|---|---|
| `environments/` | My rooms, the `load_env.py` launcher, and task scripts in `commands/` |
| `unitree_robots/` | Robot models from Unitree (G1, H1, Go2 and more) |
| `simulate/`, `simulate_python/` | Unitree's simulator, which connects to the real robot's SDK |
| `doc/` | Pictures and Unitree's original setup guide |

## How I built this

This project is built on Unitree's open-source simulator, and I used AI coding tools to help write the code. I designed the rooms, chose the tasks for the robot, and tested everything in simulation.

## Credits

The simulator, robot models and SDK bridge come from [Unitree Robotics](https://github.com/unitreerobotics/unitree_mujoco) under the BSD 3-Clause license (see `LICENSE`). Their full setup guide, covering the C++ simulator, the Python simulator, joysticks and terrain, is kept in [doc/unitree_simulator_guide.md](doc/unitree_simulator_guide.md).
