
import csv
import math
import os
import sys
import time

from controller import Supervisor


# =========================================================
# INITIALISE ROBOT
# =========================================================

robot = Supervisor()
timestep = int(robot.getBasicTimeStep())

controller_folder = os.path.dirname(os.path.abspath(__file__))

run_request_file = os.path.join(controller_folder, "run_request.txt")
gait_file = os.path.join(controller_folder, "gait.csv")
result_file = os.path.join(controller_folder, "evaluation_result.csv")
status_file = os.path.join(controller_folder, "status.txt")
ready_file = os.path.join(controller_folder, "ready.txt")
evaluation_id_file = os.path.join(controller_folder, "evaluation_id.txt")

# =========================================================
# LEGS AND JOINT ORDER
# =========================================================

right_legs = ["R1", "R2", "R3", "R4"]
left_legs = ["L1", "L2", "L3", "L4"]

all_legs = right_legs + left_legs

# The order must match chromosome.py:
# R1, R2, R3, R4, L1, L2, L3, L4
# Each leg: hip, thigh, knee

motor_names = []

for leg in all_legs:
    motor_names.append(leg + "_hip_joint")
    motor_names.append(leg + "_thigh_joint")
    motor_names.append(leg + "_knee_joint")


# =========================================================
# SETTINGS
# =========================================================

MOTOR_VELOCITY = 1.5

LOWER_STEP = math.radians(0.5)

STEPS_PER_POSE = 3

TRANSITION_TIME = 1.0

TARGET_HEIGHT = 0.300

FALL_HEIGHT_THRESHOLD = 0.14

# =========================================================
# INITIAL STANDING POSITION
# =========================================================

TARGET_ANGLES = {
    "R": {
        "hip_joint": 0.0,
        "thigh_joint": 1.07,
        "knee_joint": -0.58
    },

    "L": {
        "hip_joint": 0.0,
        "thigh_joint": -1.07,
        "knee_joint": 0.58
    }
}


# =========================================================
# GET MOTORS
# =========================================================

motors = []

for motor_name in motor_names:

    motor = robot.getDevice(motor_name)

    motor.setVelocity(MOTOR_VELOCITY)

    motors.append(motor)


print("==============================================")
print("MOTOR LIMITS")
print("==============================================")

for i, motor in enumerate(motors):

    print(
        motor_names[i],
        "Min:", motor.getMinPosition(),
        "Max:", motor.getMaxPosition()
    )


# =========================================================
# GET GPS
# =========================================================

gps = robot.getDevice("gps")
gps.enable(timestep)


# =========================================================
# HELPER FUNCTIONS
# =========================================================

def step_simulation(number_of_steps):

    for _ in range(number_of_steps):

        if robot.step(timestep) == -1:
            return False

    return True


def set_motor_positions(angles):

    for i in range(24):
        motors[i].setPosition(float(angles[i]))


def read_gait_file():

    gait = []

    with open(gait_file, "r", newline="") as file:

        reader = csv.reader(file)

        for row in reader:

            if not row:
                continue

            pose = [float(value) for value in row]

            if len(pose) != 24:
                raise ValueError(
                    "Each gait pose must contain exactly 24 angles."
                )

            if not all(math.isfinite(angle) for angle in pose):
                raise ValueError(
                    "Gait contains an invalid angle."
                )

            gait.append(pose)

    if len(gait) != 300:
        raise ValueError(
            f"Expected 300 gait poses, but found {len(gait)}."
        )

    return gait


def wait_for_run_request():

    # Signal that Webots is ready to receive a chromosome.
    with open(ready_file, "w") as file:
        file.write("ready")

    print("\nWaiting for Genetic Algorithm...")

    while not os.path.exists(run_request_file):
        if robot.step(timestep) == -1:
            sys.exit(0)

    # Read the evaluation ID sent by Python.
    with open(evaluation_id_file, "r") as file:
        evaluation_id = file.read().strip()

    print("Evaluation ID:", evaluation_id)

    # Remove the request file.
    while True:
        try:
            os.remove(run_request_file)
            break

        except PermissionError:
            time.sleep(0.1)

    print("Chromosome received. Starting evaluation.")

    return evaluation_id



# =========================================================
# LOAD GAIT
# =========================================================

print("\n==============================================")
print("LOADING GAIT")
print("==============================================")

evaluation_id = wait_for_run_request()
gait = read_gait_file()

print("Loaded", len(gait), "poses.")
print("Each pose contains 24 joint angles.")


# =========================================================
# SET INITIAL STANDING POSITION
# =========================================================

print("\n==============================================")
print("SETTING INITIAL STANDING POSITION")
print("==============================================")

for leg in right_legs:

    motors[motor_names.index(leg + "_hip_joint")].setPosition(
        TARGET_ANGLES["R"]["hip_joint"]
    )

    motors[motor_names.index(leg + "_thigh_joint")].setPosition(
        TARGET_ANGLES["R"]["thigh_joint"]
    )

    motors[motor_names.index(leg + "_knee_joint")].setPosition(
        TARGET_ANGLES["R"]["knee_joint"]
    )


for leg in left_legs:

    motors[motor_names.index(leg + "_hip_joint")].setPosition(
        TARGET_ANGLES["L"]["hip_joint"]
    )

    motors[motor_names.index(leg + "_thigh_joint")].setPosition(
        TARGET_ANGLES["L"]["thigh_joint"]
    )

    motors[motor_names.index(leg + "_knee_joint")].setPosition(
        TARGET_ANGLES["L"]["knee_joint"]
    )


# Allow the spider to reach its standing pose.
if not step_simulation(int(3 * 1000 / timestep)):
    sys.exit(0)


# =========================================================
# CHECK INITIAL HEIGHT
# =========================================================

print("\n==============================================")
print("ADJUSTING INITIAL HEIGHT")
print("==============================================")

right_thigh = TARGET_ANGLES["R"]["thigh_joint"]
right_knee = TARGET_ANGLES["R"]["knee_joint"]

left_thigh = TARGET_ANGLES["L"]["thigh_joint"]
left_knee = TARGET_ANGLES["L"]["knee_joint"]


current_position = gps.getValues()

print("Initial GPS position:", current_position)


# Gradually lower the spider until it reaches the target height.
while current_position[2] < TARGET_HEIGHT:

    right_thigh += LOWER_STEP
    right_knee -= LOWER_STEP

    left_thigh -= LOWER_STEP
    left_knee += LOWER_STEP

    for leg in right_legs:

        motors[motor_names.index(leg + "_thigh_joint")].setPosition(
            right_thigh
        )

        motors[motor_names.index(leg + "_knee_joint")].setPosition(
            right_knee
        )

    for leg in left_legs:

        motors[motor_names.index(leg + "_thigh_joint")].setPosition(
            left_thigh
        )

        motors[motor_names.index(leg + "_knee_joint")].setPosition(
            left_knee
        )

    if not step_simulation(1):
        sys.exit(0)

    current_position = gps.getValues()

    print("Current height:", current_position[2])


print("\nTarget height reached.")


# =========================================================
# CREATE ADJUSTED STANDING POSE
# =========================================================

standing_pose = []

for leg in all_legs:

    if leg in right_legs:

        standing_pose.extend([
            TARGET_ANGLES["R"]["hip_joint"],
            right_thigh,
            right_knee
        ])

    else:

        standing_pose.extend([
            TARGET_ANGLES["L"]["hip_joint"],
            left_thigh,
            left_knee
        ])


# =========================================================
# TRANSITION TO FIRST GAIT POSE
# =========================================================

print("\n==============================================")
print("TRANSITIONING TO FIRST GAIT POSE")
print("==============================================")

first_pose = gait[0]

transition_steps = max(
    1,
    int(TRANSITION_TIME * 1000 / timestep)
)

for step in range(1, transition_steps + 1):

    progress = step / transition_steps

    transition_pose = []

    for i in range(24):

        angle = (
            standing_pose[i]
            + progress * (first_pose[i] - standing_pose[i])
        )

        transition_pose.append(angle)

    set_motor_positions(transition_pose)

    if not step_simulation(1):
        sys.exit(0)


# =========================================================
# RECORD STARTING GPS POSITION
# =========================================================

start_position = gps.getValues()

print("\n==============================================")
print("STARTING GAIT")
print("==============================================")

print("Starting GPS position:", start_position)


# =========================================================
# RUN THE GAIT
# =========================================================

fall_detected = False
minimum_height = gps.getValues()[2]

poses_below_threshold = 0

for pose_number, pose in enumerate(gait):

    set_motor_positions(pose)

    if not step_simulation(STEPS_PER_POSE):
        sys.exit(0)

    current_position = gps.getValues()

    current_height = current_position[2]

    minimum_height = min(minimum_height, current_height)

    # Check whether the spider has fallen.
    if current_height < FALL_HEIGHT_THRESHOLD:

        poses_below_threshold += 1

        if not fall_detected:

            print("\n==============================================")
            print("FALL DETECTED")
            print("==============================================")

            print("Pose:", pose_number + 1)
            print("Current height:", current_height)

        fall_detected = True

    if (pose_number + 1) % 50 == 0:

        print(
            "Completed poses:",
            pose_number + 1,
            "/",
            len(gait)
        )

        print("Current GPS:", current_position)
        print("Minimum height:", minimum_height)


# =========================================================
# RECORD ENDING GPS POSITION
# =========================================================

end_position = gps.getValues()

print("\n==============================================")
print("GAIT COMPLETED")
print("==============================================")

print("Starting position:", start_position)
print("Ending position:", end_position)

print(
    "Change X:",
    end_position[0] - start_position[0]
)

print(
    "Change Y:",
    end_position[1] - start_position[1]
)

print(
    "Change Z:",
    end_position[2] - start_position[2]
)


# =========================================================
# SAVE EVALUATION RESULTS
# =========================================================

with open(result_file, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "start_x",
        "start_y",
        "start_z",
        "end_x",
        "end_y",
        "end_z",
        "minimum_height",
        "fall_detected",
        "poses_below_threshold"
    ])

    writer.writerow([
        start_position[0],
        start_position[1],
        start_position[2],
        end_position[0],
        end_position[1],
        end_position[2],
        minimum_height,
        fall_detected,
        poses_below_threshold
    ])


print("\n==============================================")
print("RESULTS SAVED")
print("==============================================")

print("Results saved to:", result_file)
print("Minimum height recorded:", minimum_height)
print("Fall detected:", fall_detected)

with open(status_file, "w") as file:
    file.write(f"finished,{evaluation_id}")

print("Reloading Webots for the next chromosome...")

robot.worldReload()