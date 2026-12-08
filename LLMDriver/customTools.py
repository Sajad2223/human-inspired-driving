from scenario.scenario import Scenario
from typing import Any


def prompts(name, description):
    def decorator(func):
        func.name = name
        func.description = description
        return func

    return decorator


ACTIONS_ALL = {
    0: 'LANE_LEFT',
    1: 'IDLE',
    2: 'LANE_RIGHT',
    3: 'FASTER',
    4: 'SLOWER'
}

ACTIONS_DESCRIPTION = {
    0: 'change lane to the left of the current lane,',
    1: 'remain in the current lane with current speed',
    2: 'change lane to the right of the current lane',
    3: 'accelerate the vehicle',
    4: 'decelerate the vehicle'
}


class getAvailableActions:
    def __init__(self, env: Any) -> None:
        self.env = env

    @prompts(name='Get Available Actions',
             description="""Useful before you make decisions, this tool let you know what are your available actions in this situation. The input to this tool should be 'ego'.""")
    def inference(self, input: str) -> str:
        outputPrefix = 'You can ONLY use one of the following actions: \n'
        availableActions = self.env.get_available_actions()
        for action in availableActions:
            outputPrefix += ACTIONS_ALL[action] + \
                '--' + ACTIONS_DESCRIPTION[action] + '; \n'
        if 1 in availableActions:
            outputPrefix += 'You should check idle action as FIRST priority. '
        if 0 in availableActions or 2 in availableActions:
            outputPrefix += 'For change lane action, CAREFULLY CHECK the safety of vehicles on target lane. '
        if 3 in availableActions:
            outputPrefix += 'Consider acceleration action carefully. '
        if 4 in availableActions:
            outputPrefix += 'The deceleration action is LAST priority. '
        outputPrefix += """\nTo check decision safety you should follow steps:
        Step 1: Get the vehicles in this lane that you may affect. Acceleration, deceleration and idle action affect the current lane, while left and right lane changes affect the corresponding lane.
        Step 2: If there are vehicles, check safety between ego and all vehicles in the action lane ONE by ONE.
        Remember to use the proper tools mentioned in the tool list ONCE a time.
        """
        return outputPrefix


class isActionSafe:
    def __init__(self) -> None:
        pass

    # @prompts(name='Check Action Safety',
    #          description="""Use this tool when you want to check the proposed action's safety. The input to this tool should be a string, which is ONLY the action name.""")
    @prompts(name='Decision-making Instructions',
             description="""This tool gives you a brief intruduction about how to ensure that the action you make is safe. The input to this tool should be a string, which is ONLY the action name.""")
    def inference(self, action: str) -> str:
        return f"""To check action safety you should follow three steps:
        Step 1: Identify the lanes affected by this action. Acceleration, deceleration and idle affect the current lane, while left and right lane changes affect the corresponding lane.
        Step 2:(Optional) Get the vehicles in this lane that you may affect, ONLY when you don't know.
        Step 3: If there are vehicles, check safety between ego and all vehicles in the action lane ONE by ONE.
        Follow the instructions and remember to use the proper tools mentioned in the tool list once a time.
        """


class getAvailableLanes:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce

    @prompts(name='Get Available Lanes',
             description="""useful when you want to know the available lanes of the vehicles. like: I want to know the available lanes of the vehicle `ego`. The input to this tool should be a string, representing the id of the vehicle.""")
    def inference(self, vid: str) -> str:
        if vid not in self.sce.vehicles:
            return "Not a valid vehicle id!"
        veh = self.sce.vehicles[vid]
        currentLaneID = veh.lane_id
        if currentLaneID not in self.sce.lanes:
            return f"Vehicle {vid} is not on a known lane yet."
        lane_obj = self.sce.lanes[currentLaneID]
        neighbors = []
        if lane_obj.left_lanes:
            neighbors.append(
                f"Left choices: {', '.join(lane_obj.left_lanes)}"
            )
        if lane_obj.right_lanes:
            neighbors.append(
                f"Right choices: {', '.join(lane_obj.right_lanes)}"
            )
        if not neighbors:
            neighbors.append("No adjacent lanes available.")
        return (
            f"The available lanes of `{vid}` are {', '.join([currentLaneID] + lane_obj.left_lanes + lane_obj.right_lanes)}. "
            f"`{currentLaneID}` is the current lane. " + ' '.join(neighbors)
        )


class getLaneInvolvedCar:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce

    @prompts(name='Get Lane Involved Car',
             description="""useful whent want to know the cars may affect your action in the certain lane. Make sure you have use tool `Get Available Lanes` first. The input is a string, representing the id of the specific lane you want to drive on, DONNOT input multiple lane_id once.""")
    def inference(self, laneID: str) -> str:
        if laneID not in self.sce.lanes:
            return "Not a valid lane id! Make sure you have use tool `Get Available Lanes` first."
        ego = self.sce.vehicles['ego']
        laneVehicles = []
        for vk, vv in self.sce.vehicles.items():
            if vk != 'ego':
                if vv.lane_id == laneID:
                    laneVehicles.append((vv.id, vv.lanePosition))
        laneVehicles.sort(key=lambda x: x[1])
        leadingCarIdx = -1
        for i in range(len(laneVehicles)):
            vp = laneVehicles[i]
            if vp[1] >= ego.lanePosition:
                leadingCarIdx = i
                break
        if leadingCarIdx == -1:
            try:
                rearingCar = laneVehicles[-1][0]
            except IndexError:
                return f'There is no car driving on {laneID},  This lane is safe, you donot need to check for any vehicle for safety! you can drive on this lane as fast as you can.'
            return f"{rearingCar} is driving on {laneID}, and it's driving behind ego car. You need to make sure that your actions do not conflict with each of the vehicles mentioned."
        elif leadingCarIdx == 0:
            leadingCar = laneVehicles[0][0]
            distance = round(laneVehicles[0][1] - ego.lanePosition, 2)
            leading_car_vel = round(self.sce.vehicles[leadingCar].speed,1)
            return f"{leadingCar} is driving at {leading_car_vel}m/s on {laneID}, and it's driving in front of ego car for {distance} meters. You need to make sure that your actions do not conflict with each of the vehicles mentioned."
        else:
            leadingCar = laneVehicles[leadingCarIdx][0]
            rearingCar = laneVehicles[leadingCarIdx-1][0]
            distance = round(laneVehicles[leadingCarIdx][1] - ego.lanePosition, 2)
            leading_car_vel = round(self.sce.vehicles[leadingCar].speed,1)
            return f"{leadingCar} and {rearingCar} is driving on {laneID}, and {leadingCar} is driving at {leading_car_vel}m/s in front of ego car for {distance} meters, while {rearingCar} is driving behind ego car. You need to make sure that your actions do not conflict with each of the vehicles mentioned."


class isChangeLaneConflictWithCar:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.TIME_HEAD_WAY = 3.0
        self.VEHICLE_LENGTH = 5.0

    @prompts(name='Is Change Lane Confict With Car',
             description="""useful when you want to know whether change lane to a specific lane is confict with a specific car, ONLY when your decision is change_lane_left or change_lane_right. The input to this tool should be a string of a comma separated string of two, representing the id of the lane you want to change to and the id of the car you want to check.""")
    def inference(self, inputs: str) -> str:
        clean = inputs.replace(' ', '') if inputs else ''
        parts = [p for p in clean.split(',') if p]
        if len(parts) != 2:
            return "Input must be 'lane_id,vehicle_id'. Example: lane_1,veh2. Use `Get Lane Involved Car` first to pick a valid vehicle."
        laneID, vid = parts
        if vid not in self.sce.vehicles:
            return "Your input is not a valid vehicle id, make sure you use `Get Lane Involved Car` tool first!"
        if laneID not in self.sce.lanes:
            return "Your input lane id is invalid. Call `Get Available Lanes` first to choose a valid target lane."
        veh = self.sce.vehicles[vid]
        ego = self.sce.vehicles['ego']
        if veh.lanePosition >= ego.lanePosition:
            relativeSpeed = ego.speed - veh.speed
            if veh.lanePosition - ego.lanePosition - self.VEHICLE_LENGTH > self.TIME_HEAD_WAY * relativeSpeed:
                return f"change lane to `{laneID}` is safe with `{vid}`."
            else:
                return f"change lane to `{laneID}` may be conflict with `{vid}`, which is unacceptable."
        else:
            relativeSpeed = veh.speed - ego.speed
            if ego.lanePosition - veh.lanePosition - self.VEHICLE_LENGTH > self.TIME_HEAD_WAY * relativeSpeed:
                return f"change lane to `{laneID}` is safe with `{vid}`."
            else:
                return f"change lane to `{laneID}` may be conflict with `{vid}`, which is unacceptable."


class isAccelerationConflictWithCar:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.TIME_HEAD_WAY = 5.0
        self.VEHICLE_LENGTH = 5.0
        self.acceleration = 4.0

    @prompts(name='Is Acceleration Conflict With Car',
             description="""useful when you want to know whether acceleration is safe with a specific car, ONLY when your decision is accelerate. The input to this tool should be a string, representing the id of the car you want to check.""")
    def inference(self, vid: str) -> str:
        if vid not in self.sce.vehicles:
            return "Your input is not a valid vehicle id, make sure you use `Get Lane Involved Car` tool first!"
        if vid == 'ego':
            return "You are checking the acceleration of ego car, which is meaningless, input a valid vehicle id please!"
        veh = self.sce.vehicles[vid]
        ego = self.sce.vehicles['ego']
        if veh.lane_id != ego.lane_id:
            return f'{vid} is not in the same lane with ego, please call `Get Lane Involved Car` and rethink your input.'
        if veh.lane_id == ego.lane_id:
            if veh.lanePosition >= ego.lanePosition:
                relativeSpeed = ego.speed + self.acceleration - veh.speed
                distance = veh.lanePosition - ego.lanePosition - self.VEHICLE_LENGTH * 2
                if distance > self.TIME_HEAD_WAY * relativeSpeed:
                    return f"acceleration is safe with `{vid}`."
                else:
                    return f"acceleration may be conflict with `{vid}`, which is unacceptable."
            else:
                return f"acceleration is safe with {vid}"
        else:
            return f"acceleration is safe with {vid}"


class isKeepSpeedConflictWithCar:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.TIME_HEAD_WAY = 5.0
        self.VEHICLE_LENGTH = 5.0

    @prompts(name='Is Keep Speed Conflict With Car',
             description="""useful when you want to know whether keep speed is safe with a specific car, ONLY when your decision is keep_speed. The input to this tool should be a string, representing the id of the car you want to check.""")
    def inference(self, vid: str) -> str:
        if vid not in self.sce.vehicles:
            return "Your input is not a valid vehicle id, make sure you use `Get Lane Involved Car` tool first!"
        if vid == 'ego':
            return "You are checking the acceleration of ego car, which is meaningless, input a valid vehicle id please!"
        veh = self.sce.vehicles[vid]
        ego = self.sce.vehicles['ego']
        if veh.lane_id != ego.lane_id:
            return f'{vid} is not in the same lane with ego, please call `Get Lane Involved Car` and rethink your input.'
        if veh.lane_id == ego.lane_id:
            if veh.lanePosition >= ego.lanePosition:
                relativeSpeed = ego.speed - veh.speed
                distance = veh.lanePosition - ego.lanePosition - self.VEHICLE_LENGTH * 2
                if distance > self.TIME_HEAD_WAY * relativeSpeed:
                    return f"keep lane with current speed is safe with {vid}"
                else:
                    return f"keep lane with current speed may be conflict with {vid}, you need consider decelerate"
            else:
                return f"keep lane with current speed is safe with {vid}"
        else:
            return f"keep lane with current speed is safe with {vid}"


class isDecelerationSafe:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.TIME_HEAD_WAY = 3.0
        self.VEHICLE_LENGTH = 5.0
        self.deceleration = 3.0

    @prompts(name='Is Deceleration Safe',
             description="""useful when you want to know whether deceleration is safe, ONLY when your decision is decelerate.The input to this tool should be a string, representing the id of the car you want to check.""")
    def inference(self, vid: str) -> str:
        if vid not in self.sce.vehicles:
            return "Your input is not a valid vehicle id, make sure you use `Get Lane Involved Car` tool first!"
        if vid == 'ego':
            return "You are checking the acceleration of ego car, which is meaningless, input a valid vehicle id please!"
        veh = self.sce.vehicles[vid]
        ego = self.sce.vehicles['ego']
        if veh.lane_id != ego.lane_id:
            return f'{vid} is not in the same lane with ego, please call `Get Lane Involved Car` and rethink your input.'
        if veh.lane_id == ego.lane_id:
            if veh.lanePosition >= ego.lanePosition:
                relativeSpeed = ego.speed - veh.speed - self.deceleration
                distance = veh.lanePosition - ego.lanePosition - self.VEHICLE_LENGTH
                if distance > self.TIME_HEAD_WAY * relativeSpeed:
                    return f"deceleration with current speed is safe with {vid}"
                else:
                    return f"deceleration with current speed may be conflict with {vid}, if you have no other choice, slow down as much as possible"
            else:
                return f"deceleration with current speed is safe with {vid}"
        else:
            return f"deceleration with current speed is safe with {vid}"


class getMergeGapSafety:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.TIME_HEADWAY = 3.0
        self.VEHICLE_LENGTH = 5.0

    @prompts(name='Check Merge Gap Safety',
             description="""Useful for handling on-ramps or lane merges. The input should be the target lane id (string). The tool reports the closest lead and trailing vehicles and whether the gaps are sufficient for a smooth merge.""")
    def inference(self, lane_id: str) -> str:
        if lane_id not in self.sce.lanes:
            return "Not a valid lane id! Make sure you have used `Get Available Lanes` first."
        ego = self.sce.vehicles['ego']
        lane_vehicles = [v for v in self.sce.vehicles.values()
                          if v.presence and v.id != 'ego' and v.lane_id == lane_id]
        lane_vehicles.sort(key=lambda v: v.lanePosition)
        lead = None
        trailing = None
        for veh in lane_vehicles:
            if veh.lanePosition > ego.lanePosition:
                lead = veh
                break
        for veh in reversed(lane_vehicles):
            if veh.lanePosition < ego.lanePosition:
                trailing = veh
                break
        messages = []
        if lead:
            gap = lead.lanePosition - ego.lanePosition - self.VEHICLE_LENGTH
            rel_speed = ego.speed - lead.speed
            safe = gap > self.TIME_HEADWAY * max(rel_speed, 0.1)
            messages.append(f"Lead `{lead.id}` is {gap:.1f}m ahead with relative speed {rel_speed:.1f}m/s. {'Gap is safe.' if safe else 'Gap is tight, consider slowing down.'}")
        else:
            messages.append("No lead vehicle detected in target lane.")
        if trailing:
            gap = ego.lanePosition - trailing.lanePosition - self.VEHICLE_LENGTH
            rel_speed = trailing.speed - ego.speed
            safe = gap > self.TIME_HEADWAY * max(rel_speed, 0.1)
            messages.append(f"Trailing `{trailing.id}` is {gap:.1f}m behind with relative speed {rel_speed:.1f}m/s. {'Gap is safe.' if safe else 'Gap may be unsafe, wait for a larger gap.'}")
        else:
            messages.append("No trailing vehicle detected in target lane.")
        messages.append("Recommendation: proceed only if both gaps are safe; otherwise adjust speed and retry.")
        return ' '.join(messages)


class getOvertakeEtiquette:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce
        self.SAFE_TIME_HEADWAY = 2.5

    @prompts(name='Overtaking Etiquette Helper',
             description="""Use this when considering overtaking another vehicle. Input should be the id of the vehicle you intend to pass. The tool returns recommended checks for safe overtaking.""")
    def inference(self, vid: str) -> str:
        if vid not in self.sce.vehicles:
            return "Not a valid vehicle id!"
        target = self.sce.vehicles[vid]
        ego = self.sce.vehicles['ego']
        if not target.presence:
            return f"{vid} is not currently present."
        gap = target.lanePosition - ego.lanePosition - 5.0
        rel_speed = ego.speed - target.speed
        headway_ok = gap > self.SAFE_TIME_HEADWAY * max(rel_speed, 0.1)
        hints = [
            f"Current gap to `{vid}` is {gap:.1f}m with relative speed {rel_speed:.1f}m/s.",
            "Check target lane availability with `Get Available Lanes` and `Get Lane Involved Car`.",
            "Ensure you can return to the original lane with a similar safe gap after passing.",
        ]
        if headway_ok:
            hints.append("Gap is reasonable for an overtake. Proceed cautiously and signal lane changes.")
        else:
            hints.append("Gap is short for an overtake. Build more distance before committing.")
        return ' '.join(hints)


class getFollowingTimeHeadway:
    def __init__(self, sce: Scenario) -> None:
        self.sce = sce

    @prompts(name='Following Distance Checker',
             description="""Estimate the current time headway to the vehicle ahead in your lane. Input should be the lane id you are following in (often your current lane).""")
    def inference(self, lane_id: str) -> str:
        if lane_id not in self.sce.lanes:
            return "Not a valid lane id!"
        ego = self.sce.vehicles['ego']
        lane_vehicles = [v for v in self.sce.vehicles.values() if v.presence and v.lane_id == lane_id and v.id != 'ego']
        lane_vehicles.sort(key=lambda v: v.lanePosition)
        lead = None
        for veh in lane_vehicles:
            if veh.lanePosition >= ego.lanePosition:
                lead = veh
                break
        if not lead:
            return "No vehicle ahead in this lane. Maintain vigilance and set speed reasonably."
        gap = lead.lanePosition - ego.lanePosition - 5.0
        rel_speed = max(ego.speed - lead.speed, 0.0)
        if rel_speed <= 0:
            headway = float('inf')
        else:
            headway = gap / max(rel_speed, 1e-3)
        status = "comfortable" if headway >= self.sce.risk_time_headway else "tight"
        return f"Lead `{lead.id}` detected {gap:.1f}m ahead with headway ~{headway:.1f}s ({status}). Adjust speed if headway is below {self.sce.risk_time_headway:.1f}s."


class trafficControlGuidance:
    def __init__(self) -> None:
        pass

    @prompts(name='Traffic Control Guidance',
             description="""Remind yourself how to react if traffic controls (signals, speed advisories, construction signs) are present. Input should be the control type, e.g., `speed_limit_90` or `construction`.""")
    def inference(self, control: str) -> str:
        return (
            f"For `{control}`, prioritize safety: maintain generous headway, reduce speed smoothly, and avoid abrupt lane changes. "
            "If the control conflicts with a previous decision, adjust your plan and re-check safety with the available tools."
        )
