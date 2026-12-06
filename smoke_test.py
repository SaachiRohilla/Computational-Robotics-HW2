"""Check starter inputs and helper conventions; does not test student solutions."""
import math
from starter import load, wrap

assert wrap(math.pi) == -math.pi
profile = load('speed_limits')
assert len(profile['s_rad']) == len(profile['interval_caps_rad_s']) + 1
assert all(a < b for a,b in zip(profile['s_rad'],profile['s_rad'][1:]))
log = load('localization_log')
truth = load('localization_truth')['states']
assert len(log['records']) == len(truth) - 1 == 20
for j,row in enumerate(log['records'],1):
    assert row['step'] == j and row['timestamp_s'] == 4*j
    assert len(row['odometry']) == 3 and len(row['bearings']) == len(log['landmarks'])
print('Starter checks passed.')
