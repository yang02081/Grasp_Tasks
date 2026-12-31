from pathlib import Path
import numpy as np
import mujoco
import mujoco.viewer


ROOT = Path(__file__).resolve().parents[1]

UR5_XML = (
    ROOT
    / "universal-robots-ur5-mjcf"
    / "universal-robots-ur5"
    / "universal-robots-ur5.xml"
)

GRIPPER_XML = (
    ROOT
    / "mujoco_menagerie"
    / "robotiq_2f85"
    / "2f85.xml"
)


def build_robot(scene_builder=None):

    # 1. 加载两个独立模型
    arm = mujoco.MjSpec.from_file(str(UR5_XML))
    gripper = mujoco.MjSpec.from_file(str(GRIPPER_XML))

    # 使用Robotiq夹爪原始接触动力学配置
    arm.option.impratio = 10
    arm.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC

    # 添加地面
    arm.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[2, 2, 0.1],
        pos=[0, 0, 0],
        rgba=[0.7, 0.7, 0.7, 1]
    )

    # 添加主灯光
    arm.worldbody.add_light(
        name="main_light",
        pos=[-0.5, -1.0, 2.0],
        dir=[0.5, 1.0, -2.0],
        ambient=[0.35, 0.35, 0.35],
        diffuse=[0.55, 0.55, 0.55],
        specular=[0.0, 0.0, 0.0]
    )

    # 添加辅助灯光
    arm.worldbody.add_light(
        name="side_light",
        pos=[1.0, 1.0, 1.5],
        dir=[-1.0, -1.0, -1.5],
        ambient=[0.20, 0.20, 0.20],
        diffuse=[0.30, 0.30, 0.30],
        specular=[0.0, 0.0, 0.0],
        castshadow=0
    )  

    # 柜体正面辅助光源
    arm.worldbody.add_light(
        name="cabinet_light",
        pos=[0.55, -0.02, 0.35],
        dir=[0.0, -1.0, -0.15],
        ambient=[0.10, 0.10, 0.10],
        diffuse=[0.40, 0.40, 0.40],
        specular=[0.0, 0.0, 0.0],
        cutoff=35.0,
        castshadow=0
    )

    # 2. 找到UR5末端工具坐标系
    tool = arm.body("tool0")

    if tool is None:
        raise ValueError("UR5 tool0 body not found")

    # 3. 创建夹爪安装坐标系
    mount = tool.add_frame(
        name="gripper_mount",
        pos=[0, 0, 0],
        quat=[1, 0, 0, 0]
    )

    # 4. 将夹爪挂载到机械臂末端
    arm.attach(
        gripper,
        frame=mount,
        prefix="gripper_"
    )

    # 5. 在编译前设置重力补偿
    # 仅对当前已有的机器人刚体设置重力补偿
    for body in arm.bodies:
        if body.name != "world":
            body.gravcomp = 1.0

    # 添加任务场景
    if scene_builder is not None:
        scene_builder(arm)

    # 6. 编译集成后的模型
    model = arm.compile()

    # Disable camera headlight
    model.vis.headlight.active = 0

    # ======================================
    # 调整 MuJoCo 内置相机灯光
    # ======================================

    model.vis.headlight.ambient[:] = [0.15, 0.15, 0.15]

    model.vis.headlight.diffuse[:] = [0.15, 0.15, 0.15]

    model.vis.headlight.specular[:] = [0.0, 0.0, 0.0]

    # 7. 创建仿真数据
    data = mujoco.MjData(model)

    # UR5 六个关节名称
    joint_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    # 初始关节角度（degree）
    home_deg = [0, -90, 90, -90, -90, 0]

    # 转换为弧度
    home_q = np.deg2rad(home_deg)

    # 设置初始关节状态及控制目标
    for name, angle in zip(joint_names, home_q):

        joint_id = model.joint(name).id
        qpos_id = model.jnt_qposadr[joint_id]

        data.qpos[qpos_id] = angle

        actuator_id = model.actuator(name + "_act").id
        data.ctrl[actuator_id] = angle

    # 夹爪初始控制指令
    gripper_id = model.actuator("gripper_fingers_actuator").id
    data.ctrl[gripper_id] = 0

    mujoco.mj_forward(model, data)

    print("\n===== Gravity Compensation =====")

    for i in range(1, model.nbody):

        print(
            f"{model.body(i).name:30s}"
            f"{model.body_gravcomp[i]:.2f}"
        )

    print("\nGravity compensation forces:")
    print(data.qfrc_gravcomp)

    print("\nBias forces (gravity + Coriolis):")
    print(data.qfrc_bias)

    tcp_id = model.site("gripper_pinch").id
    print("\n===== TCP Information =====")
    print("TCP position:", data.site_xpos[tcp_id])
    print("TCP orientation:")
    print(data.site_xmat[tcp_id].reshape(3, 3))

    return model, data

def test_stability(model, data, duration=5.0):

    joint_names = [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint"
    ]

    qpos_ids = [
        model.jnt_qposadr[model.joint(name).id]
        for name in joint_names
    ]

    actuator_ids = [
        model.actuator(name + "_act").id
        for name in joint_names
    ]

    tcp_id = model.site("gripper_pinch").id

    # 创建独立的测试状态，不影响原始机器人状态
    test_data = mujoco.MjData(model)

    test_data.qpos[:] = data.qpos
    test_data.qvel[:] = data.qvel
    test_data.ctrl[:] = data.ctrl

    mujoco.mj_forward(model, test_data)

    target_q = test_data.ctrl[actuator_ids].copy()
    initial_tcp = test_data.site_xpos[tcp_id].copy()

    # 执行5秒物理仿真
    steps = int(duration / model.opt.timestep)

    for _ in range(steps):
        mujoco.mj_step(model, test_data)

    mujoco.mj_forward(model, test_data)

    actual_q = test_data.qpos[qpos_ids].copy()
    final_tcp = test_data.site_xpos[tcp_id].copy()

    error = np.rad2deg(actual_q - target_q)

    print("\n===== Stability Test =====")

    print(f"{'Joint':<25} {'Target':>10} "
          f"{'Actual':>10} {'Error':>10}")

    for name, target, actual, err in zip(
        joint_names,
        np.rad2deg(target_q),
        np.rad2deg(actual_q),
        error
    ):
        print(
            f"{name:<25}"
            f"{target:>10.2f}"
            f"{actual:>10.2f}"
            f"{err:>10.2f}"
        )

    print("\nInitial TCP:", initial_tcp)
    print("Final TCP:", final_tcp)

    tcp_error = np.linalg.norm(
        final_tcp - initial_tcp
    ) * 1000

    print(f"TCP drift: {tcp_error:.3f} mm")

    print("\nActuator forces:")
    print(test_data.actuator_force[actuator_ids])

    print("\nContact count:", test_data.ncon)

if __name__ == "__main__":

    model, data = build_robot()

    print("Robot integration successful!")
    print("Bodies:", model.nbody)
    print("Joints:", model.njnt)
    print("DoF:", model.nv)
    print("Actuators:", model.nu)

    print("\nActuator names:")

    for i in range(model.nu):
        print(i, model.actuator(i).name)

    print("\nSite names:")

    for i in range(model.nsite):
        print(i, model.site(i).name)

    # 姿态稳定性测试
    test_stability(model, data)

    # 启动仿真窗口
    mujoco.viewer.launch(model, data)