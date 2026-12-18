#!/bin/bash
set -Ee -o pipefail

# 不建议 sudo 运行整个脚本。
# 如果 MicroXRCEAgent 需要 sudo，请用：
# XRCE_USE_SUDO=1 ./start_all_nodes.sh
if [ "$EUID" -eq 0 ]; then
    echo "ERROR: 不建议使用 sudo 运行整个启动脚本。"
    echo "如果只有 MicroXRCEAgent 需要 sudo，请这样运行："
    echo "XRCE_USE_SUDO=1 ./start_all_nodes.sh"
    exit 1
fi

XRCE_USE_SUDO="${XRCE_USE_SUDO:-0}"

BASE_DIR="${HOME}/.lvi_slam_runtime"
PID_FILE="${BASE_DIR}/lvi_slam_nodes.pid"
LOG_ROOT="${BASE_DIR}/logs"
RUN_TIME="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${LOG_ROOT}/${RUN_TIME}"

mkdir -p "${BASE_DIR}"
mkdir -p "${LOG_DIR}"

safe_source()
{
    local setup_file="$1"

    if [ ! -f "${setup_file}" ]; then
        echo "ERROR: 找不到环境文件：${setup_file}"
        exit 1
    fi

    # ROS2 的 setup.bash 不适合在 set -u 下 source
    # 所以这里专门关闭 nounset，避免 AMENT_TRACE_SETUP_FILES unbound variable
    set +u
    source "${setup_file}"
    set -u
}

check_old_pid_file()
{
    if [ ! -f "${PID_FILE}" ]; then
        return
    fi

    local has_running=0

    while IFS='|' read -r name pid pgid logfile cmd; do
        if [[ -z "${name:-}" || "${name}" == \#* ]]; then
            continue
        fi

        if [[ -n "${pid:-}" ]] && ps -p "${pid}" > /dev/null 2>&1; then
            echo "发现上一次启动的进程仍在运行：${name}, PID=${pid}, PGID=${pgid}"
            has_running=1
        fi
    done < "${PID_FILE}"

    if [ "${has_running}" -eq 1 ]; then
        echo ""
        echo "请先运行关闭脚本："
        echo "./stop_all_nodes.sh"
        exit 1
    fi

    echo "发现旧 PID 文件，但进程已不存在，自动清理。"
    rm -f "${PID_FILE}"
}

start_proc()
{
    local name="$1"
    shift

    local logfile="${LOG_DIR}/${name}.log"

    echo ""
    echo "start ${name} ..."
    echo "log: ${logfile}"

    # 使用 setsid 让每个启动项拥有独立进程组，方便 stop 脚本整体关闭
    setsid "$@" > "${logfile}" 2>&1 &

    local pid=$!
    sleep 0.5

    local pgid
    pgid="$(ps -o pgid= -p "${pid}" 2>/dev/null | tr -d ' ')"

    echo "${name}|${pid}|${pgid}|${logfile}|$*" >> "${PID_FILE}"

    sleep 0.8

    if ps -p "${pid}" > /dev/null 2>&1; then
        echo "[OK] ${name} started, PID=${pid}, PGID=${pgid}"
    else
        echo "[FAILED] ${name} 启动失败，最后 50 行日志如下："
        tail -n 50 "${logfile}" || true
    fi
}

check_old_pid_file

echo "# name|pid|pgid|logfile|command" > "${PID_FILE}"

echo "loading ROS2 humble environment ..."
safe_source "/opt/ros/humble/setup.bash"

echo "loading livox_mid_360 environment ..."
safe_source "${HOME}/livox_ros_ws/install/setup.bash"

echo "loading camera environment ..."
safe_source "${HOME}/hardware_ws/install/setup.bash"

echo "loading fast_livo2 environment ..."
safe_source "${HOME}/fast_livo2_ws/install/setup.bash"

echo ""
echo "runtime dir: ${BASE_DIR}"
echo "pid file: ${PID_FILE}"
echo "log dir: ${LOG_DIR}"

# 如果 MicroXRCEAgent 需要 sudo，只给它单独 sudo，不要 sudo 整个脚本
if [ "${XRCE_USE_SUDO}" = "1" ]; then
    echo ""
    echo "MicroXRCEAgent 将使用 sudo 启动。"
    echo "正在检查 sudo 权限..."
    sudo -v

    XRCE_CMD=(
        sudo -E
        MicroXRCEAgent
        serial
        --dev
        /dev/ttyTHS1
        -b
        921600
    )
else
    XRCE_CMD=(
        MicroXRCEAgent
        serial
        --dev
        /dev/ttyTHS1
        -b
        921600
    )
fi

echo ""
echo "start fly controller imu ..."
start_proc "micro_xrce_agent" "${XRCE_CMD[@]}"

sleep 1
start_proc "fmu_imu_sub" ros2 run fmu_imu_sub fmu_imu_sub_node

echo ""
echo "start mid360 ..."
sleep 1
start_proc "livox_mid360" ros2 launch livox_ros_driver2 msg_MID360_launch.py

echo ""
echo "start camera ..."
sleep 1
if [[ "${1:-cuda}" == cuda && "${2:-xfeat}" == xfeat ]]; then
    start_proc "camera" ros2 run jh_camera_pkg camera_node --ros-args -p publish_every_n_frames:=1
else
    start_proc "camera" ros2 run jh_camera_pkg camera_node
fi

echo ""
echo "start robustfeat_livo ..."
sleep 1
start_proc "robustfeat_livo" "${HOME}/robustfeat-ros2/run-live.sh" "${1:-cuda}" "${2:-xfeat}"

echo ""
echo "start slam_to_fmu ..."
sleep 1
start_proc "slam_to_fmu" ros2 run slam_to_fmu slam_to_fmu_node

echo ""
echo "start rc_to_cmd ..."
sleep 1
start_proc "rc_to_cmd" ros2 run rc_to_cmd rc_to_cmd

echo ""
echo "start px4_ctrl ..."
sleep 1
start_proc "px4_ctrl" ros2 run px4_ctrl px4_ctrl_node

echo ""
echo "=== all nodes started ==="
echo "PID file: ${PID_FILE}"
echo "Log dir : ${LOG_DIR}"
