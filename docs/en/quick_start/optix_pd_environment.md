# Common Environment Preparation for PD Disaggregation Optimization

This document covers multi-node PD disaggregation optimization. It uses four Atlas 800I A3 servers and a vLLM Ascend container as an example, where node A is the control node. Each machine uses 16 device nodes (0 to 15). Replace the machines, devices, models, and paths in the commands according to your actual environment. You can skip the corresponding steps if the environment already exists.

```mermaid
flowchart TB
    subgraph common["1. Prepare each of the four machines"]
        direction LR
        A["A · Control node"]
        B["B · Worker node"]
        C["C · Worker node"]
        D["D · Worker node"]
    end
    common --> env["2. Each node: prepare NPUs, the vLLM Ascend container, and models"]
    A --> tools["3. Node A: install msmodeling/OptiX"]
    tools --> agent["4. Agent method: install the Agent, which prepares AISBench"]
    tools --> cli["4. CLI method: install AISBench"]
    A -. "SSH management and deployment" .-> B
    A -. "SSH management and deployment" .-> C
    A -. "SSH management and deployment" .-> D
```

All four machines require the image and accessible model files. You can use shared storage or prepare them separately. Install OptiX only on node A. With the Agent method, the Agent can help prepare AISBench.

## 1. Configuring Passwordless SSH Connections

Run the following commands on the **host** of node A to prepare a dedicated key for the control node and add the public key to the four hosts. The example uses the same SSH account and port for all four hosts. Replace them with actual values. The account must have permission to operate the Docker containers on each host.

```bash
# [REQUIRED] SSH account, port, and IP addresses of the four hosts
export OPTIX_SSH_USER='worker'
export OPTIX_SSH_PORT=22
export OPTIX_HOST_A='192.0.2.10'
export OPTIX_HOST_B='192.0.2.11'
export OPTIX_HOST_C='192.0.2.12'
export OPTIX_HOST_D='192.0.2.13'

sudo install -d -m 700 -o root -g root /data/optix-ssh
# Skip this line if a usable root-owned key already exists
sudo ssh-keygen -t ed25519 -f /data/optix-ssh/id_ed25519 -N ''

for host in "$OPTIX_HOST_A" "$OPTIX_HOST_B" "$OPTIX_HOST_C" "$OPTIX_HOST_D"; do
  sudo ssh-copy-id -o UserKnownHostsFile=/data/optix-ssh/known_hosts -i /data/optix-ssh/id_ed25519.pub -p "$OPTIX_SSH_PORT" "$OPTIX_SSH_USER@$host"
done
```

On the first connection, confirm the host fingerprint in the terminal and enter the login password. Do not send the password or the private key to the Agent. The example creates a passwordless dedicated key as root for the containers that run as root. Store `/data/optix-ssh` securely. Use a key dedicated to this task and do not reuse personal or team shared keys. If a dedicated key for this task already exists, ensure that the directory, the key, and the host fingerprint file are owned by root and that the private key permissions are 600. The administrator limits Docker permissions and the machines and sources that can be accessed. Revoke the authorization and delete the dedicated key after the task is complete.

The PD plug-in does not read aliases, `IdentityFile`, or `ProxyJump` from `~/.ssh/config`. Enter the actual addresses and use the default key path or an SSH agent with loaded keys. If a jump host is required, ask the administrator for a forwarding address that can be connected directly.

Check that all four machines display `SSH OK`:

```bash
for host in "$OPTIX_HOST_A" "$OPTIX_HOST_B" "$OPTIX_HOST_C" "$OPTIX_HOST_D"; do
  sudo ssh -i /data/optix-ssh/id_ed25519 -o UserKnownHostsFile=/data/optix-ssh/known_hosts -o BatchMode=yes -p "$OPTIX_SSH_PORT" "$OPTIX_SSH_USER@$host" 'echo SSH OK'
done
```

When you create the container on node A later, this key directory is mounted into the container, and the connection and Docker permissions are verified again inside the container.

## 2. Preparing Models

Download a model from [Hugging Face](https://huggingface.co/models) or [ModelScope](https://modelscope.cn/models), or reuse existing model files. This document uses `DeepSeek-V4-Flash-w8a8-mtp` as an example, and the model directory is `/mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp`. The four machines can use a shared directory, or each machine can download the same model version to the same path.

Replace the model name and path according to your actual environment. If you do not have a model, you can download one from ModelScope by referring to the following commands. Replace the model ID and directory with actual values:

```bash
python3 -m venv ~/modelscope-env
~/modelscope-env/bin/pip install modelscope
~/modelscope-env/bin/modelscope download --model '<organization-name/model-name>' \
  --local_dir /mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp
```

With shared storage, download the model once. Without shared storage, download it on each machine.

## 3. Downloading the Image and Starting the Container: Running on Each of the Four Hosts

### 3.1 Checking the Hosts

```bash
npu-smi info
ls -l /dev/davinci{0..15}
docker version
```

Confirm that the devices and Docker work properly.

### 3.2 Downloading the Matching Image

Select an image that matches the hardware, driver, and PD Connector from [vLLM Ascend installation instructions](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html). Determine the complete image address or digest that matches the deployment environment, and then run the following commands on the four hosts:

```bash
# Replace with the actual image tag that matches your deployment environment and do not use latest
export IMAGE='quay.io/ascend/vllm-ascend:v0.27.1rc1-a3'
docker pull "$IMAGE"
docker image inspect "$IMAGE" --format '{{json .RepoDigests}}'
```

Use the same image version on all four machines, and confirm that the image supports PD disaggregated deployment.

### 3.3 Creating Containers

The tool logs in to the hosts over SSH and operates the containers. The following example maps the 16 device nodes (0 to 15) of each machine. If the device numbers differ, modify the corresponding `--device` option.

The example creates and mounts `/data/msmodeling` on the four hosts, and the container path is `/workspace/msmodeling`. Install msmodeling and OptiX only on node A. You can customize the directory, but you must modify the mount command and the subsequent paths accordingly.

The container on node A must mount the SSH key directory prepared in section 1. The example commands also mount the same path on the other nodes. If this is not required, you can delete that mount line on nodes B, C, and D. You can also customize the container name `optix-pd`. After you change it, replace the container name in all `docker exec` commands and in the optimization configuration. This document mounts the host path `/mnt/share/weights` to the same path in the container.

```bash
mkdir -p /data/msmodeling

docker run -d --name optix-pd \
  --network host --shm-size 512g \
  --device /dev/davinci0 --device /dev/davinci1 \
  --device /dev/davinci2 --device /dev/davinci3 \
  --device /dev/davinci4 --device /dev/davinci5 \
  --device /dev/davinci6 --device /dev/davinci7 \
  --device /dev/davinci8 --device /dev/davinci9 \
  --device /dev/davinci10 --device /dev/davinci11 \
  --device /dev/davinci12 --device /dev/davinci13 \
  --device /dev/davinci14 --device /dev/davinci15 \
  --device /dev/davinci_manager --device /dev/devmm_svm --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /mnt/share/weights:/mnt/share/weights:ro \
  -v /data/msmodeling:/workspace/msmodeling \
  -v /data/optix-ssh:/root/.ssh:ro \
  --entrypoint /bin/bash "$IMAGE" -lc 'sleep infinity'
```

The shared memory size in the example is 512 GB. Adjust it according to the host memory and load. RDMA deployment also requires mapping devices such as `/dev/infiniband` and setting the corresponding permissions and network parameters based on the selected image and network plan. The device administrator must confirm these settings. The preceding basic container commands cannot replace the RDMA/HCCL configuration. With host networking, all services on the same host share the port space. Therefore, you must avoid the ports already used by existing services.

Check the four containers:

```bash
docker exec optix-pd npu-smi info
docker exec optix-pd test -f /mnt/share/weights/DeepSeek-V4-Flash-w8a8-mtp/config.json
docker exec optix-pd bash -lc 'command -v vllm; vllm --help >/dev/null'
docker exec optix-pd python3 -c 'import vllm, vllm_ascend; print("vLLM imports OK")'
```

Run the following commands on the host of node A to verify that the container can connect to the four hosts without a password and has permission to access the containers on each host:

```bash
for host in "$OPTIX_HOST_A" "$OPTIX_HOST_B" "$OPTIX_HOST_C" "$OPTIX_HOST_D"; do
  docker exec optix-pd ssh -o BatchMode=yes -p "$OPTIX_SSH_PORT" "$OPTIX_SSH_USER@$host" \
    'docker exec optix-pd bash -lc "command -v vllm && echo OK"'
done
```

Continue after all four machines display the vLLM path and `OK`. If you reopened the terminal, set the SSH account, port, and IP addresses from section 1 again.

Acceptance criteria: the container runs continuously, all 16 device nodes are visible, the model is visible, and the vLLM command and the Ascend plug-in are available. For image mount requirements, see [official quick start](https://docs.vllm.ai/projects/ascend/en/main/getting_started/quick_start.html) and follow the instructions for the corresponding version.

## 4. Installing OptiX and AISBench on the Control Node

On the host of node A, run `docker exec -it optix-pd bash` to enter the container. Run the following commands in the container.

### 4.1 Downloading the msmodeling Tool

msmodeling is the tool repository that contains OptiX and the optimization Skill. The following commands download the master branch of the main repository to the mount directory created in the preceding section:

```bash
git clone --branch master https://gitcode.com/Ascend/msmodeling.git /tmp/msmodeling-source
cp -a /tmp/msmodeling-source/. /workspace/msmodeling/
cd /workspace/msmodeling
```

On the first run, the target directory must be empty. If the tool already exists, do not copy it again. Run `git pull --ff-only origin master` in that directory to get the latest code. If there are local modifications, preserve and resolve them first. After you update the code, run the following installation commands again.

### 4.2 Installing OptiX

The dependency installation may take some time. If the downloads are slow, you can use a PyPI mirror in China: `export UV_DEFAULT_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple`. Some dependencies have separate download sources.

First, install uv by following [uv installation instructions](https://docs.astral.sh/uv/getting-started/installation/). Then run the following commands in the root directory of the msmodeling repository:

```bash
uv sync
uv run msmodeling optix --help
```

If the help information is displayed, OptiX is installed. vLLM and AISBench each use a separate environment.

### 4.3 Installing AISBench

AISBench sends requests and measures throughput and latency. **With the Agent method, you can skip this section and section 4.4** and let the Agent check and install AISBench during the optimization task. With the CLI method, install AISBench in a separate environment in the container on node A by following these steps. For installation methods, see [AISBench official repository](https://github.com/AISBench/benchmark).

```bash
uv venv --python 3.10 /opt/aisbench-venv
uv pip install --python /opt/aisbench-venv/bin/python 'setuptools<81' \
  ais_bench_benchmark==3.1.20260630
/opt/aisbench-venv/bin/ais_bench --help

# Expose only the AISBench command so that the Python in the separate environment does not override the Python of vLLM
mkdir -p /opt/optix-deploy/bin
ln -sfn /opt/aisbench-venv/bin/ais_bench /opt/optix-deploy/bin/ais_bench
export OPTIX_DEPLOY_PATH=/opt/optix-deploy
export PATH="/opt/optix-deploy/bin:$PATH"
```

Pinned versions make the results easier to reproduce. The subsequent optimization requires the two environment variables to remain in effect in the current terminal. After you re-enter the container or open a new terminal, run the two `export` commands again. You can customize the installation path. If you change it, adjust the commands and environment variables accordingly.

### 4.4 Verifying the Deployment Commands

With the CLI method, keep the environment variables in effect after you complete section 4.3, and run the following commands in the root directory of the msmodeling repository. With the Agent method, you can let the Agent check them:

```bash
uv run python - <<'PY'
from optix.deploy_env import resolve_deploy_context, validate_deploy_stack
ctx, env = resolve_deploy_context()
validate_deploy_stack(engine="vllm", benchmark="ais_bench", env=env, ctx=ctx)
PY
```

Confirm that the log displays the paths of `vllm` and `ais_bench`. If vLLM is in a separate environment, set the paths by referring to [deployment environment instructions](../install_guide/msmodeling_optix_env_and_deployment_stack.md).

After the preparation is complete, choose the [Agent method](optix_agent_pd_disaggregation.md) or the [CLI method](optix_pso_pd_disaggregation.md).
