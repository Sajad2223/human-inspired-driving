from scenario.baseClass import Lane, Vehicle
from typing import List, Dict
from datetime import datetime
from rich import print
import sqlite3
import json
import os


class Scenario:
    def __init__(
        self,
        vehicleCount: int,
        database: str = None,
        lane_count: int = 4,
        has_on_ramp: bool = False,
        log_headway_metrics: bool = True,
        risk_time_headway: float = 3.0,
    ) -> None:
        self.lane_count = lane_count
        self.has_on_ramp = has_on_ramp
        self.log_headway_metrics = log_headway_metrics
        self.risk_time_headway = risk_time_headway
        self.lanes: Dict[str, Lane] = {}
        self.getRoadgraph()
        self.vehicles: Dict[str, Vehicle] = {}
        self.vehicleCount = vehicleCount
        self.initVehicles()
        self.previous_speeds: Dict[str, float] = {vid: 0.0 for vid in self.vehicles}
        self.last_headway_metrics: Dict[str, Dict[str, float]] = {}

        if database:
            self.database = database
        else:
            self.database = datetime.now().strftime('%Y-%m-%d_%H-%M-%S') + '.db'

        if os.path.exists(self.database):
            os.remove(self.database)

        conn = sqlite3.connect(self.database)
        cur = conn.cursor()
        cur.execute(
            """CREATE TABLE IF NOT EXISTS vehINFO(
                frame INT,
                id TEXT,
                x REAL,
                y REAL,
                lane_id TEXT,
                speedx REAL,
                speedy REAL,
                speed REAL,
                speed_delta REAL,
                lead_vehicle TEXT,
                lead_gap REAL,
                time_to_collision REAL,
                PRIMARY KEY (frame, id));"""
        )
        cur.execute(
            """CREATE TABLE IF NOT EXISTS decisionINFO(
                frame INT PRIMARY KEY,
                scenario TEXT,
                thoughtsAndActions TEXT,
                finalAnswer TEXT,
                outputParser TEXT,
                collisionFlag INT,
                comfortScore REAL);"""
        )
        conn.commit()
        conn.close()

        self.frame = 0

    def getRoadgraph(self):
        for i in range(self.lane_count):
            lid = 'lane_' + str(i)
            leftLanes = []
            rightLanes = []
            for j in range(i + 1, self.lane_count):
                rightLanes.append('lane_' + str(j))
            for k in range(0, i):
                leftLanes.append('lane_' + str(k))
            self.lanes[lid] = Lane(
                id=lid, laneIdx=i,
                left_lanes=leftLanes,
                right_lanes=rightLanes
            )

        if self.has_on_ramp:
            ramp_id = f"ramp_{self.lane_count}"
            # allow merging into the right-most lane
            main_lane_id = f"lane_{self.lane_count - 1}"
            self.lanes[ramp_id] = Lane(
                id=ramp_id,
                laneIdx=self.lane_count,
                left_lanes=[main_lane_id],
                right_lanes=[],
            )
            # expose the ramp as a right-lane option for the outermost lane
            self.lanes[main_lane_id].right_lanes.append(ramp_id)

    def initVehicles(self):
        for i in range(self.vehicleCount):
            vid = 'ego' if i == 0 else 'veh' + str(i)
            self.vehicles[vid] = Vehicle(id=vid)

    def _collect_lane_view(self):
        lane_view: Dict[str, List[Vehicle]] = {lid: [] for lid in self.lanes}
        for veh in self.vehicles.values():
            if veh.presence and veh.lane_id in lane_view:
                lane_view[veh.lane_id].append(veh)
        for values in lane_view.values():
            values.sort(key=lambda v: v.lanePosition)
        return lane_view

    def _calc_headway_metrics(self) -> Dict[str, Dict[str, float]]:
        lane_view = self._collect_lane_view()
        metrics: Dict[str, Dict[str, float]] = {}
        for lane_id, vehicles in lane_view.items():
            for i, veh in enumerate(vehicles):
                lead = vehicles[i + 1] if i + 1 < len(vehicles) else None
                lead_gap = None
                ttc = None
                lead_id = None
                if lead:
                    lead_gap = lead.lanePosition - veh.lanePosition - 5.0
                    relative_speed = veh.speed - lead.speed
                    if relative_speed > 0:
                        ttc = lead_gap / max(relative_speed, 1e-3)
                    lead_id = lead.id
                metrics[veh.id] = {
                    'lead_vehicle': lead_id,
                    'lead_gap': lead_gap,
                    'time_to_collision': ttc,
                }
        return metrics

    def upateVehicles(self, observation: List[List], frame: int):
        self.frame = frame
        conn = sqlite3.connect(self.database)
        cur = conn.cursor()
        # update vehicle state cache
        for i in range(len(observation)):
            vid = 'ego' if i == 0 else 'veh' + str(i)
            presence, x, y, vx, vy = observation[i]
            if presence:
                veh = self.vehicles[vid]
                veh.presence = True
                self.previous_speeds[vid] = veh.speed
                veh.updateProperty(x, y, vx, vy)
            else:
                self.vehicles[vid].clear()

        headway_metrics = self._calc_headway_metrics() if self.log_headway_metrics else {}
        self.last_headway_metrics = headway_metrics

        for i in range(len(observation)):
            vid = 'ego' if i == 0 else 'veh' + str(i)
            presence, x, y, vx, vy = observation[i]
            if not presence:
                continue
            veh = self.vehicles[vid]
            lead_info = headway_metrics.get(vid, {})
            speed_delta = veh.speed - self.previous_speeds.get(vid, veh.speed)
            cur.execute(
                '''INSERT INTO vehINFO VALUES (?,?,?,?,?,?,?,?,?,?,?,?);''',
                (
                    frame,
                    vid,
                    float(x),
                    float(y),
                    veh.lane_id,
                    float(vx),
                    float(vy),
                    float(veh.speed),
                    float(speed_delta),
                    lead_info.get('lead_vehicle'),
                    lead_info.get('lead_gap'),
                    lead_info.get('time_to_collision'),
                )
            )

        conn.commit()
        conn.close()

    def export2json(self):
        scenario = {}
        scenario['lanes'] = []
        scenario['vehicles'] = []
        for lv in self.lanes.values():
            scenario['lanes'].append(lv.export2json())
        scenario['ego_info'] = self.vehicles['ego'].export2json()

        for vv in self.vehicles.values():
            if vv.presence:
                scenario['vehicles'].append(vv.export2json())

        return json.dumps(scenario)

    def describe_frame(self) -> str:
        lane_view = self._collect_lane_view()
        summary = []
        for lane_id, vehicles in lane_view.items():
            lane_text = f"{lane_id}: "
            vehicle_states = []
            for veh in vehicles:
                status = f"{veh.id}@{veh.lanePosition:.1f}m({veh.speed:.1f}m/s)"
                vehicle_states.append(status)
            summary.append(lane_text + ', '.join(vehicle_states))
        return '\n'.join(summary)
