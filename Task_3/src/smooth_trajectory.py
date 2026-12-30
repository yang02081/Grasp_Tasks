import numpy as np


def execute_smooth_trajectory(
    robot,
    path,
    step_fn,
    collision_fn,
    wait_tracking_fn,
    dt,
    max_velocity=0.25,
    soft_error_deg=0.3,
    hard_error_deg=0.8,
    tracking_timeout=2.0
):

    """
    Execute a joint-space path using continuous
    quintic interpolation and adaptive progress.
    """

    if path is None or len(path) == 0:

        raise RuntimeError("Empty trajectory")

    if (
        dt <= 0
        or max_velocity <= 0
        or not 0 <= soft_error_deg < hard_error_deg
    ):

        raise ValueError("Invalid trajectory parameters")

    max_tracking_error = 0.0

    max_settled_error = 0.0

    control_steps = 0

    slowdown_steps = 0

    blocked_time = 0.0

    # Follow the original planned edges.
    # Do not create unchecked shortcuts.

    for segment_index in range(1, len(path)):

        start_q = np.asarray(

            path[segment_index - 1],

            dtype=float
        )

        target_q = np.asarray(

            path[segment_index],

            dtype=float
        )

        distance = np.max(

            np.abs(target_q - start_q)

        )

        if distance < 1e-8:

            continue

        # Quintic interpolation has a peak
        # normalized velocity of 1.875.

        duration = max(

            0.5,

            1.875 * distance / max_velocity
        )

        progress_time = 0.0

        command = start_q.copy()

        robot.set_joint_positions(command)

        while progress_time < duration:

            actual_q = robot.get_joint_positions()

            tracking_error = np.max(

                np.abs(

                    np.rad2deg(

                        command - actual_q

                    )

                )

            )

            max_tracking_error = max(

                max_tracking_error,

                float(tracking_error)

            )

            # ==================================
            # Adaptive trajectory progress
            # ==================================

            if tracking_error <= soft_error_deg:

                speed_scale = 1.0

            elif tracking_error >= hard_error_deg:

                speed_scale = 0.0

            else:

                speed_scale = (

                    hard_error_deg

                    - tracking_error

                ) / (

                    hard_error_deg

                    - soft_error_deg

                )

            if speed_scale < 1.0:

                slowdown_steps += 1

            if speed_scale <= 0.01:

                blocked_time += dt

            else:

                blocked_time = 0.0

            if blocked_time > tracking_timeout:

                raise RuntimeError(

                    "Smooth trajectory tracking timeout"

                )

            progress_time = min(

                duration,

                progress_time + speed_scale * dt

            )

            s = progress_time / duration

            alpha = (

                10 * s**3

                - 15 * s**4

                + 6 * s**5

            )

            command = (

                start_q

                + alpha * (

                    target_q - start_q

                )

            )

            robot.set_joint_positions(command)

            step_fn()

            control_steps += 1

            # Preserve online collision monitoring.

            if control_steps % 10 == 0:

                collision_fn()

        # Stop and verify only at original RRT
        # vertices, rather than every 2-degree step.

        robot.set_joint_positions(target_q)

        collision_fn()

        settled_error = wait_tracking_fn(target_q)

        max_settled_error = max(

            max_settled_error,

            float(settled_error)

        )

    final_error = np.max(

        np.abs(

            np.rad2deg(

                np.asarray(path[-1])

                - robot.get_joint_positions()

            )

        )

    )

    return {

        "path_nodes": len(path),

        "control_steps": control_steps,

        "slowdown_steps": slowdown_steps,

        "max_tracking_error_deg":

            max_tracking_error,

        "max_settled_joint_error_deg":

            max_settled_error,

        "final_joint_error_deg":

            float(final_error)

    }