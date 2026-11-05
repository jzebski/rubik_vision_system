import sys
import os
os.environ['WEBOTS_HOME'] = '/home/jakub/Webots/webots'
webots_python_path = os.path.expanduser('/home/jakub/Webots/webots/lib/controller/python')
if webots_python_path not in sys.path:
    sys.path.append(webots_python_path)

from controller import Supervisor, Motor


# FUNKCJA do generowania sześcianu reprezentującego kostkę Rubika w symulacji Webots
# WEJŚCIA:
#   -> supervisor: obiekt nadzorcy w symulacji Webots
#   -> size: rozmiar kostki w symulacji - długość krawędzi sześcianu (w metrach)
#   -> x, y, z: współrzędne startowego położenia kostki w przestrzeni (w metrach)
# WYJŚCIA:
#   -> obiekt kostki Rubika w symulacji
def generate_cube(supervisor, size=0.056, x=-0.131, y=0.328, z=0.088):
    old_cube = supervisor.getFromDef('KOSTKA')
    if old_cube is not None:
        old_cube.remove()

    s = size / 2.0
    cube_node_string = f"""
    DEF KOSTKA Solid {{
      translation {x} {y} {z}
      children [
        # Dół (-Z) - Żółty
        Transform {{ translation 0 0 {-s} children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 1 0 }} }} geometry Box {{ size {size} {size} 0.001 }} }} ] }}
        # Góra (+Z) - Biały
        Transform {{ translation 0 0 {s} children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 1 1 }} }} geometry Box {{ size {size} {size} 0.001 }} }} ] }}
        # Tył (-Y) - Niebieski
        Transform {{ translation 0 {-s} 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 0 0.2 1 }} }} geometry Box {{ size {size} 0.001 {size} }} }} ] }}
        # Przód (+Y) - Zielony
        Transform {{ translation 0 {s} 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 0 0.8 0 }} }} geometry Box {{ size {size} 0.001 {size} }} }} ] }}
        # Lewo (-X) - Pomarańczowy
        Transform {{ translation {-s} 0 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 0.5 0 }} }} geometry Box {{ size 0.001 {size} {size} }} }} ] }}
        # Prawo (+X) - Czerwony
        Transform {{ translation {s} 0 0 children [ Shape {{ appearance Appearance {{ material Material {{ diffuseColor 1 0 0 }} }} geometry Box {{ size 0.001 {size} {size} }} }} ] }}
      ]
      contactMaterial "object"
      boundingObject Box {{ size {size * 0.99} {size * 0.99} {size * 0.99} }}
      physics Physics {{
        density -1
        mass 0.1
      }}
    }}
    """
    root = supervisor.getRoot()
    root_children_field = root.getField('children')
    root_children_field.importMFNodeFromString(-1, cube_node_string)

    return supervisor.getFromDef('KOSTKA')


# FUNKCJA do generowania prostopadłościanów będących częściami podstawki blokującej kostki
# WEJŚCIA:
#   -> supervisor: obiekt nadzorcy w symulacji
#   -> nazwa: nazwa obiektu prostopadłościanu w symulacji
#   -> x, y, z: współrzędne startowego położenia prostopadłościanu w przestrzeni (w metrach)
#   -> dx, dy, dz: wymiary prostopadłościanu (w metrach)
# WYJŚCIA:
#   -> obiekt prostopadłościanu w symulacji
def generate_table(supervisor, name, x=-0.131, y=0.328, z=0.0, dx=0.5, dy=0.5, dz=0.03):
    old_table = supervisor.getFromDef(name)
    if old_table is not None:
        old_table.remove()

    table_node_string = f"""
    DEF {name} Solid {{
      translation {x} {y} {z}
      children [
        Shape {{
          appearance Appearance {{
            material Material {{ diffuseColor 0.3 0.3 0.3 }}
          }}
          geometry Box {{ size {dx} {dy} {dz} }}
        }}
      ]
      boundingObject Box {{ size {dx} {dy} {dz} }}
    }}
    """
    root = supervisor.getRoot()
    root.getField('children').importMFNodeFromString(-1, table_node_string)


def create_gripper(supervisor):
    ur3e_node = supervisor.getSelf()
    if ur3e_node is None:
        return

    tool_slot = ur3e_node.getField('toolSlot')
    if tool_slot.getCount() > 0:
        return

    gripper_vrml = "Robotiq2f85Gripper { }"
    tool_slot.importMFNodeFromString(-1, gripper_vrml)


def wait_steps(supervisor, steps_count=30, time_step=16):
    for _ in range(steps_count):
        if supervisor.step(time_step) == -1:
            break


def set_cube_physics(cube_node, en=True):
    phys_f = cube_node.getField('physics')
    if not en:
        if phys_f.getSFNode() is not None:
            phys_f.removeSF()
    else:
        if phys_f.getSFNode() is None:
            phys_f.importSFNodeFromString('''
            Physics {
              density -1
              mass 0.1
            }
            ''')
            cube_node.resetPhysics()


def open_gripper_wb(supervisor, position):
    gripper_motor = supervisor.getDevice('ROBOTIQ 2F-85 Gripper::left finger joint')
    if gripper_motor is not None:
        gripper_motor.setPosition(position)
        vacuum = supervisor.getDevice('vacuum gripper')
        vacuum.turnOff()
    wait_steps(supervisor, steps_count=30)


def close_gripper_wb(supervisor, position):
    gripper_motor = supervisor.getDevice('ROBOTIQ 2F-85 Gripper::left finger joint')
    if gripper_motor is not None:
        gripper_motor.setPosition(position)
        vacuum = supervisor.getDevice('vacuum gripper')
        vacuum.turnOn()
    wait_steps(supervisor, steps_count=30)