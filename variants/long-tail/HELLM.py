import argparse
import os
import yaml
import gymnasium as gym
import highway_env  # Registers the highway-v0 environment.
from gymnasium.wrappers import RecordVideo
from langchain.chat_models import AzureChatOpenAI, ChatOpenAI

from scenario.scenario import Scenario
from scenario.longtail_scenarios import generate_scenario_config, sample_random_longtail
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
)
from LLMDriver.memory_bank import EpisodeLogger, FailureMemoryBank
from LLMDriver.reason_reflect import reflect_on_action, summarize_lessons
from LLMDriver.safety import safe_filter
from metrics import episode_metrics


def build_llm():
    OPENAI_CONFIG = yaml.load(open('config.yaml'), Loader=yaml.FullLoader)
    if OPENAI_CONFIG['OPENAI_API_TYPE'] == 'azure':
        os.environ["OPENAI_API_TYPE"] = OPENAI_CONFIG['OPENAI_API_TYPE']
        os.environ["OPENAI_API_VERSION"] = OPENAI_CONFIG['AZURE_API_VERSION']
        os.environ["OPENAI_API_BASE"] = OPENAI_CONFIG['AZURE_API_BASE']
        os.environ["OPENAI_API_KEY"] = OPENAI_CONFIG['AZURE_API_KEY']
        llm = AzureChatOpenAI(
            deployment_name=OPENAI_CONFIG['AZURE_MODEL'],
            temperature=0,
            max_tokens=1024,
            request_timeout=60
        )
    elif OPENAI_CONFIG['OPENAI_API_TYPE'] == 'openai':
        os.environ["OPENAI_API_KEY"] = OPENAI_CONFIG['OPENAI_KEY']
        llm = ChatOpenAI(
            temperature=0,
            model_name='gpt-3.5-turbo-1106',
            max_tokens=1024,
            request_timeout=60
        )
    else:
        raise ValueError("Unknown OPENAI_API_TYPE in config.yaml")
    return llm


def prepare_env(config):
    env = gym.make('highway-v0', render_mode="rgb_array")
    env.configure(config)
    env = RecordVideo(env, './results-video', name_prefix=f"highwayv0_{config.get('scenario_type','generic')}")
    env.unwrapped.set_record_video_wrapper(env)
    obs, info = env.reset(seed=config.get("seed"))
    env.render()
    return env, obs


def build_agents(llm, env, vehicle_count, database):
    sce = Scenario(vehicle_count, database)
    toolModels = [
        getAvailableActions(env),
        getAvailableLanes(sce),
        getLaneInvolvedCar(sce),
        isChangeLaneConflictWithCar(sce),
        isAccelerationConflictWithCar(sce),
        isKeepSpeedConflictWithCar(sce),
        isDecelerationSafe(sce),
        isActionSafe(),
    ]
    driver = DriverAgent(llm, toolModels, sce, verbose=True)
    output_parser = OutputParser(sce, llm)
    return sce, driver, output_parser


def run_episode(llm, episode_idx: int, args, failure_bank: FailureMemoryBank):
    config = (
        generate_scenario_config(seed=episode_idx, scenario_type=args.scenario)
        if args.scenario
        else sample_random_longtail(seed=episode_idx, curriculum=args.curriculum)
    )
    env, obs = prepare_env(config)
    vehicle_count = config["observation"].get("vehicles_count", 15)
    database = f"results-db/highwayv0_episode{episode_idx}.db"
    sce, driver, output_parser = build_agents(llm, env, vehicle_count, database)

    logger = EpisodeLogger()
    logger.start_episode(config)
    lessons = failure_bank.retrieve_similar(config.get("scenario_type", "unknown"))
    lessons_text = summarize_lessons(lessons)

    output = None
    terminated = truncated = False
    frame = 0
    rewards = []
    collisions = 0
    offroad = 0
    last_reflection = ""
    try:
        while not (terminated or truncated):
            sce.upateVehicles(obs, frame)
            driver.agentRun(output, lessons=lessons_text)
            da_output = driver.exportThoughts()
            last_reflection = reflect_on_action(llm, sce.export2json(), da_output["answer"])
            output = output_parser.agentRun(da_output)
            output, safety_applied = safe_filter(obs, output)
            obs, reward, terminated, truncated, info = env.step(output["action_id"])
            env.render()
            env.unwrapped.automatic_rendering_callback = env.video_recorder.capture_frame()
            rewards.append(reward)
            if isinstance(info, dict):
                collisions += int(info.get("crashed", False))
                offroad += int(info.get("offroad", False))
            logger.log_step(
                frame,
                observation=obs.tolist() if hasattr(obs, "tolist") else obs,
                action=output,
                reasoning=da_output.get("thoughts"),
                reflection=last_reflection,
                safety_applied=safety_applied,
            )
            frame += 1
    finally:
        env.close()

    failure_type = None
    if collisions:
        failure_type = "collision"
    elif offroad:
        failure_type = "offroad"

    metrics = episode_metrics(rewards, collisions, offroad)
    log_path = logger.finalize(not failure_type, failure_type, metrics)

    if failure_type:
        failure_bank.add_failure(
            scenario_type=config.get("scenario_type", "unknown"),
            summary=last_reflection,
            failure_type=failure_type,
            prompt=da_output.get("thoughts", ""),
            response=da_output.get("answer", ""),
            features=sce.export2json(),
        )
    return log_path, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--scenario", type=str, default=None, help="Optional fixed scenario type")
    parser.add_argument("--curriculum", action="store_true", help="Use curriculum ordering for long-tail sampling")
    args = parser.parse_args()

    os.makedirs('results-db/', exist_ok=True)
    llm = build_llm()
    failure_bank = FailureMemoryBank()

    for ep in range(args.episodes):
        log_path, metrics = run_episode(llm, ep, args, failure_bank)
        print(f"Episode {ep} finished. Log saved to {log_path}. Metrics: {metrics}")


if __name__ == "__main__":
    main()
