CS460/560 | Assignment 2 starter

Start with Assignment_2_Fall2026.pdf. It lists what to implement,
what to verify, what to submit, and how each part is scored.

Setup
-----
Use Python 3.11 or 3.12. Unzip the package, open a terminal in the
extracted folder, and run:

  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install -r requirements.txt
  python arm_smoke_test.py
  python smoke_test.py

On Windows PowerShell, use .venv\Scripts\Activate.ps1 to activate.
If python3 is not recognized there, use python to create the environment.

What is supplied
----------------
Q1: Use ArmScene("A") and ArmScene("B") with the same planner. The helper
    loads the matching XML and checks contacts with every box in that scene.
    See data/q1_scene_comparison.png for sampled joint-space maps. Keep the
    planner settings and collision-check spacing fixed. No GUI is needed.
Q2: data/speed_limits.json supplies the arm segment and limits. Verify
    this segment in Scene A with the same helper. You do not need your Q1 output.
Q3–6: data/localization_log.json holds odometry, bearings, landmark
      IDs, noise variances, and the initial belief. Bearing entries and
      variances follow landmark_ids order. Use localization_truth.json
      only for evaluation; its first pose is at time zero, followed by one
      pose per record. Q6 is for CS560 only.
starter.py provides a JSON loader and an angle-wrapping helper.

Submission
----------
Make one Canvas submission per team with two separate attachments: the
report PDF and a ZIP of the code, results, and team README. Do not put the
report in the ZIP. See Q5 for the report and the claim audit.
You may use any AI tools for coding, debugging, plotting, analysis, or
writing. In the team README, say what AI helped with and what you verified,
or say you did not use it. Do not submit prompt logs. Follow the course's
citation and collaboration rules.
