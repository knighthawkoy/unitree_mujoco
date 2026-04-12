"""Example: Robot stands at the piano with hands ready."""

DESCRIPTION = "Stand at the piano with hands at keyboard height (demo)"

# Piano key mapping for reference:
# White keys (C4-B5): key_C4, key_D4, key_E4, key_F4, key_G4, key_A4, key_B4
#                     key_C5, key_D5, key_E5, key_F5, key_G5, key_A5, key_B5
# Black keys: key_Cs4, key_Ds4, key_Fs4, key_Gs4, key_As4
#             key_Cs5, key_Ds5, key_Fs5, key_Gs5, key_As5
#
# Hand actuator indices (after 29 body actuators):
#   Left hand  [29-39]: thumb_0/1/2, middle_0/1, index_0/1, ring_0/1, pinky_0/1
#   Right hand [40-50]: thumb_0/1/2, index_0/1, middle_0/1, ring_0/1, pinky_0/1

def run(model, data):
    # Placeholder - movement commands will go here
    pass
