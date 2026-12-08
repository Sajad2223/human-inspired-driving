import os
import yaml
import numpy as np
import gymnasium as gym
import highway_env  # noqa: F401 - registers highway-v0 environment
from gymnasium.wrappers import RecordVideo
from langchain.chat_models import AzureChatOpenAI, ChatOpenAI

from scenario.scenario import Scenario
from LLMDriver.driverAgent import DriverAgent
from LLMDriver.outputAgent import OutputParser
from LLMDriver.customTools import (
    getAvailableActions,
    getAvailableLanes,
    getLaneInvolvedCar,
    isChangeLaneConflictWithCar,
    isAccelerationConflictWithCar,
    isKeepSpeedConflictWithCar,
    isDecelerationSafe,
    isActionSafe,
    getMergeGapSafety,
    getOvertakeEtiquette,
    getFollowingTimeHeadway,
    trafficControlGuidance,
)
from LLMDriver.memory_bank import EpisodeLogger, FailureMemoryBank

OPENAI_CONFIG = yaml.load(open('config.yaml'), Loader=yaml.FullLoader)

llm_cfg = OPENAI_CONFIG.get('llm', OPENAI_CONFIG)
provider = llm_cfg.get('provider', llm_cfg.get('OPENAI_API_TYPE', 'openai'))

if provider == 'azure':
    os.environ["OPENAI_API_TYPE"] = 'azure'
    os.environ["OPENAI_API_VERSION"] = llm_cfg['AZURE_API_VERSION']
    os.environ["OPENAI_API_BASE"] = llm_cfg['AZURE_API_BASE']
    os.environ["OPENAI_API_KEY"] = llm_cfg['AZURE_API_KEY']
    llm = AzureChatOpenAI(
        deployment_name=llm_cfg['AZURE_MODEL'],
        temperature=llm_cfg.get('temperature', 0),
        max_tokens=llm_cfg.get('max_tokens', 1024),
        request_timeout=llm_cfg.get('request_timeout', 60)
    )
else:
    os.environ["OPENAI_API_KEY"] = llm_cfg['OPENAI_KEY']
    llm = ChatOpenAI(
        temperature=llm_cfg.get('temperature', 0),
        model_name=llm_cfg.get('model_name', 'gpt-3.5-turbo-1106'),
        max_tokens=llm_cfg.get('max_tokens', 1024),
        request_timeout=llm_cfg.get('request_timeout', 60)
    )


# environment & scenario settings
env_cfg = OPENAI_CONFIG.get('environment', {})
scenario_cfg = OPENAI_CONFIG.get('scenario', {})
output_cfg = OPENAI_CONFIG.get('output', {})

vehicleCount = env_cfg.get('vehicles_count', 15)
target_speeds = env_cfg.get('target_speeds', list(np.linspace(0, 32, 9)))

config = {
    "observation": {
        "type": "Kinematics",
        "features": ["presence", "x", "y", "vx", "vy"],
        "absolute": True,
        "normalize": False,
        "vehicles_count": vehicleCount,
        "see_behind": True,
    },
    "action": {
        "type": "DiscreteMetaAction",
        "target_speeds": target_speeds,
    },
    "duration": env_cfg.get('duration', 40),
    "vehicles_density": env_cfg.get('vehicles_density', 2),
    "show_trajectories": env_cfg.get('show_trajectories', True),
    "render_agent": env_cfg.get('render_agent', True),
    "lanes_count": scenario_cfg.get('lanes_count', env_cfg.get('lanes_count', 4)),
}

if env_cfg.get('random_seed') is not None:
    config["seed"] = env_cfg['random_seed']


env = gym.make('highway-v0', render_mode="rgb_array")
env.configure(config)
env = RecordVideo(
    env, output_cfg.get('results_video_dir', './results-video'),
    name_prefix=output_cfg.get('run_name', 'highwayv0')
)
env.unwrapped.set_record_video_wrapper(env)
obs, info = env.reset()
env.render()

# scenario and driver agent setting
results_db_dir = output_cfg.get('results_db_dir', 'results-db')
if not os.path.exists(results_db_dir):
    os.mkdir(results_db_dir)
run_name = output_cfg.get('run_name', 'highwayv0')
database = os.path.join(results_db_dir, f"{run_name}.db")
sce = Scenario(
    vehicleCount,
    database,
    lane_count=scenario_cfg.get('lanes_count', config['lanes_count']),
    has_on_ramp=scenario_cfg.get('has_on_ramp', False),
    log_headway_metrics=scenario_cfg.get('log_headway_metrics', True),
    risk_time_headway=scenario_cfg.get('risk_time_headway', 3.0),
)
toolModels = [
    getAvailableActions(env),
    getAvailableLanes(sce),
    getLaneInvolvedCar(sce),
    isChangeLaneConflictWithCar(sce),
    isAccelerationConflictWithCar(sce),
    isKeepSpeedConflictWithCar(sce),
    isDecelerationSafe(sce),
    isActionSafe(),
    getMergeGapSafety(sce),
    getOvertakeEtiquette(sce),
    getFollowingTimeHeadway(sce),
    trafficControlGuidance(),
]
DA = DriverAgent(llm, toolModels, sce, verbose=True)
outputParser = OutputParser(sce, llm)
output = None
done = truncated = False
frame = 0
final_info = {}
final_reward = 0.0
memory_bank = FailureMemoryBank(output_cfg.get('failure_memory_db', os.path.join(results_db_dir, 'failure_memory.db')))
episode_logger = EpisodeLogger(
    run_name=run_name,
    scenario_type='highway-v0',
    scenario_config=scenario_cfg,
    env_config=env_cfg,
    output_dir=output_cfg.get('results_episode_dir', 'results-episodes'),
    seed=env_cfg.get('random_seed'),
    memory_bank=memory_bank,
)
lessons_block = ""
if memory_bank:
    similar_cases = memory_bank.retrieve_similar_cases(
        scenario_type='highway-v0',
        scenario_params=scenario_cfg,
        env_config=env_cfg,
        top_k=3,
    )
    if similar_cases:
        lesson_lines = []
        for case in similar_cases:
            line = (
                f"[Case #{case.get('failure_id')}] {case.get('summary', '').strip()}"
                f" — Reason: {case.get('reason', '').strip()}"
                f"; Lesson: {case.get('lesson', '').strip()}"
            )
            lesson_lines.append(line)
        lessons_block = "\n".join(lesson_lines)

DA.set_lessons(lessons_block)
episode_error = None
try:
    while not (done or truncated):
        sce.upateVehicles(obs, frame)
        scenario_snapshot = sce.export2json()
        print("Frame overview:\n" + sce.describe_frame())
        DA.agentRun(output)
        da_output = DA.exportThoughts()
        output = outputParser.agentRun(da_output)
        env.render()
        env.unwrapped.automatic_rendering_callback = env.video_recorder.capture_frame()
        obs, reward, done, truncated, info = env.step(output["action_id"])
        final_info = info or {}
        final_reward = reward
        episode_logger.log_step(
            frame=frame,
            scenario_json=scenario_snapshot,
            decision=output,
            thoughts=da_output.get('thoughts', ''),
            answer=da_output.get('answer', ''),
            prompt=getattr(DA, 'latest_prompt', ''),
            env_info=info,
            headway_metrics=sce.last_headway_metrics,
        )
        print(output)
        frame += 1
except Exception as exc:  # noqa: BLE001 - capture for logging
    episode_error = exc
finally:
    status = "success"
    failure_type = None

    if episode_error is not None:
        status = "failure"
        failure_type = "exception"
        final_info = {"error": str(episode_error), **final_info}
    elif final_info.get('crashed'):
        status = "failure"
        failure_type = "collision"
    elif final_info.get('offroad'):
        status = "failure"
        failure_type = "offroad"
    elif truncated and not done:
        status = "failure"
        failure_type = "timeout"

    outcome_payload = {
        "done": done,
        "truncated": truncated,
        "info": final_info,
        "reward": final_reward,
    }
    if episode_logger:
        episode_logger.finalize(status=status, failure_type=failure_type, outcome=outcome_payload)

    env.close()
    if episode_error:
        raise episode_error
