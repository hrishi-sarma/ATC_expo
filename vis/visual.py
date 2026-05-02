import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import time
import json
from typing import Dict, List, Any
from collections import deque
import ollama
import pickle
import os

# Must import sklearn classes before loading pickled models
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler

# Page config MUST be first Streamlit command
st.set_page_config(
    page_title="ATC Orchestrator - Trajectory Detection",
    page_icon="✈️",
    layout="wide"
)



class TrajectoryTracker:
    """Tracks aircraft trajectories over time"""
    
    def __init__(self, history_length=20):
        self.history_length = history_length
        self.trajectories = {}  
    
    def update(self, ac_id: str, state: Dict):
        """Add new state to trajectory history"""
        if ac_id not in self.trajectories:
            self.trajectories[ac_id] = deque(maxlen=self.history_length)
        
        self.trajectories[ac_id].append({
            'timestamp': time.time(),
            'position': state['position'].copy(),
            'speed': state['speed'],
            'heading': state['heading'],
            'vertical_rate': state.get('vertical_rate', 0),
            'phase': state['phase']
        })
    
    def get_trajectory(self, ac_id: str) -> List[Dict]:
        """Get full trajectory history for aircraft"""
        return list(self.trajectories.get(ac_id, []))
    
    def extract_temporal_features(self, ac_id: str) -> Dict:
        """Extract temporal features from trajectory"""
        trajectory = self.get_trajectory(ac_id)
        
        if len(trajectory) < 5:
            return {
                'speed_variance': 0.0,
                'heading_variance': 0.0,
                'speed_change_rate': 0.0,
                'heading_change_rate': 0.0,
                'path_straightness': 1.0,
                'num_sharp_turns': 0,
                'altitude_variance': 0.0,
                'erratic_score': 0.0
            }
        
        # Extract sequences
        speeds = [s['speed'] for s in trajectory]
        headings = [s['heading'] for s in trajectory]
        altitudes = [s['position'].get('z', 0) for s in trajectory]
        
        # Calculate features
        speed_variance = np.var(speeds)
        heading_variance = np.var(headings)
        altitude_variance = np.var(altitudes)
        
        # Speed changes
        speed_changes = [abs(speeds[i] - speeds[i-1]) for i in range(1, len(speeds))]
        speed_change_rate = np.mean(speed_changes) if speed_changes else 0
        
        # Heading changes
        heading_changes = []
        for i in range(1, len(headings)):
            diff = abs(headings[i] - headings[i-1])
            if diff > 180:
                diff = 360 - diff
            heading_changes.append(diff)
        heading_change_rate = np.mean(heading_changes) if heading_changes else 0
        
        # Count sharp turns (heading change > 45° in one step)
        num_sharp_turns = sum(1 for h in heading_changes if h > 45)
        
        # Path straightness
        if len(trajectory) >= 2:
            positions = [(s['position']['x'], s['position']['y']) for s in trajectory]
            direct_dist = np.sqrt((positions[-1][0] - positions[0][0])**2 + 
                                 (positions[-1][1] - positions[0][1])**2)
            path_length = sum(np.sqrt((positions[i][0] - positions[i-1][0])**2 + 
                                     (positions[i][1] - positions[i-1][1])**2)
                            for i in range(1, len(positions)))
            path_straightness = direct_dist / path_length if path_length > 0 else 1.0
        else:
            path_straightness = 1.0
        
        # Erratic score (composite metric)
        erratic_score = (
            (speed_variance / 100) * 0.2 +
            (heading_variance / 100) * 0.3 +
            (speed_change_rate / 10) * 0.2 +
            (heading_change_rate / 20) * 0.2 +
            (1 - path_straightness) * 0.1
        )
        
        return {
            'speed_variance': speed_variance,
            'heading_variance': heading_variance,
            'speed_change_rate': speed_change_rate,
            'heading_change_rate': heading_change_rate,
            'path_straightness': path_straightness,
            'num_sharp_turns': num_sharp_turns,
            'altitude_variance': altitude_variance,
            'erratic_score': erratic_score
        }
    
    def clear(self, ac_id: str = None):
        """Clear trajectory history"""
        if ac_id:
            self.trajectories.pop(ac_id, None)
        else:
            self.trajectories.clear()


class EnsembleAnomalyDetector:
    """Ensemble of Isolation Forest, LOF, and One-Class SVM"""
    
    def __init__(self, name="detector"):
        self.name = name
        self.scaler = StandardScaler()
        self.isolation_forest = IsolationForest(
            contamination=0.1,
            random_state=42,
            n_estimators=150,
            max_samples=256
        )
        self.lof = LocalOutlierFactor(
            contamination=0.1,
            novelty=True,
            n_neighbors=25
        )
        self.ocsvm = OneClassSVM(
            kernel='rbf',
            gamma='auto',
            nu=0.1
        )
        self.is_trained = False
    
    def fit(self, X_normal: np.ndarray):
        X_scaled = self.scaler.fit_transform(X_normal)
        self.isolation_forest.fit(X_scaled)
        self.lof.fit(X_scaled)
        self.ocsvm.fit(X_scaled)
        self.is_trained = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        X_scaled = self.scaler.transform(X)
        pred_if = self.isolation_forest.predict(X_scaled)
        pred_lof = self.lof.predict(X_scaled)
        pred_svm = self.ocsvm.predict(X_scaled)
        votes = np.column_stack([pred_if, pred_lof, pred_svm])
        ensemble_pred = np.where(np.sum(votes == -1, axis=1) >= 2, -1, 1)
        return ensemble_pred
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.is_trained:
            raise ValueError("Model not trained yet!")
        X_scaled = self.scaler.transform(X)
        score_if = self.isolation_forest.score_samples(X_scaled)
        score_lof = -self.lof.score_samples(X_scaled)
        score_svm = self.ocsvm.score_samples(X_scaled)
        scores = np.column_stack([score_if, score_lof, score_svm])
        avg_score = np.mean(scores, axis=1)
        anomaly_prob = 1 / (1 + np.exp(avg_score))
        normal_prob = 1 - anomaly_prob
        return np.column_stack([normal_prob, anomaly_prob])



class AnomalyDetectionSystem:
    """Enhanced anomaly detection with trajectory tracking"""
    
    def __init__(self):
        self.ground_detector = None
        self.airspace_detector = None
        self.trajectory_tracker = TrajectoryTracker(history_length=20)
        self.load_models()
    
    def load_models(self):
        """Load pre-trained ensemble models"""
        try:
            if os.path.exists("ground_anomaly_ensemble.pkl"):
                with open("ground_anomaly_ensemble.pkl", "rb") as f:
                    self.ground_detector = pickle.load(f)
                st.success("Loaded ground anomaly detector")
            else:
                st.warning("ground_anomaly_ensemble.pkl not found. Using fallback detection.")
            
            if os.path.exists("airspace_anomaly_ensemble.pkl"):
                with open("airspace_anomaly_ensemble.pkl", "rb") as f:
                    self.airspace_detector = pickle.load(f)
                st.success("Loaded airspace anomaly detector")
            else:
                st.warning("airspace_anomaly_ensemble.pkl not found. Using fallback detection.")
        except Exception as e:
            st.error(f"Model loading error: {e}")
            st.info("Models will use fallback rule-based detection")
    
    def detect_ground_anomaly(self, aircraft_data: Dict) -> Dict[str, Any]:
        """Detect ground-based anomalies using point-based + trajectory analysis"""
        ac_id = aircraft_data.get('id', 'UNKNOWN')
        
        # Update trajectory
        self.trajectory_tracker.update(ac_id, aircraft_data)
        
        # Get temporal features
        temporal_features = self.trajectory_tracker.extract_temporal_features(ac_id)
        
        result = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'anomaly_types': [],
            'confidence': 0.0,
            'temporal_features': temporal_features
        }

        # === POINT-BASED DETECTION ===
        point_anomaly = self._detect_point_anomaly_ground(aircraft_data)
        
        # === TRAJECTORY-BASED DETECTION ===
        traj_anomaly = self._detect_trajectory_anomaly_ground(ac_id, temporal_features, aircraft_data)
        
        # Combine results
        if point_anomaly['anomaly_detected'] or traj_anomaly['anomaly_detected']:
            result['anomaly_detected'] = True
            result['anomaly_types'] = list(set(
                point_anomaly['anomaly_types'] + traj_anomaly['anomaly_types']
            ))
            result['anomaly_score'] = max(point_anomaly['anomaly_score'], 
                                         traj_anomaly['anomaly_score'])
            result['confidence'] = max(point_anomaly['confidence'], 
                                      traj_anomaly['confidence'])

        return result
    
    def _detect_point_anomaly_ground(self, aircraft_data: Dict) -> Dict:
        """Point-based ground anomaly detection"""
        result = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'anomaly_types': [],
            'confidence': 0.0
        }

        pos = aircraft_data.get("position", {})
        phase = aircraft_data.get("phase", "")
        speed = aircraft_data.get("speed", 0)

        # Runway incursion
        if phase == "taxi" and pos.get("y", 0) > 60:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("UNAUTHORIZED_RUNWAY_PRESENCE")
            result['anomaly_score'] = 0.95
            result['confidence'] = 0.9

        # Excessive taxi speed
        if phase == "taxi" and speed > 15:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("EXCESSIVE_TAXI_SPEED")
            result['anomaly_score'] = max(result['anomaly_score'], 0.8)
            result['confidence'] = 0.8

        # Unauthorized movement while parked
        if phase == "parked" and speed > 0:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("UNAUTHORIZED_MOVEMENT")
            result['anomaly_score'] = max(result['anomaly_score'], 0.85)
            result['confidence'] = 0.8

        return result
    
    def _detect_trajectory_anomaly_ground(self, ac_id: str, temporal: Dict, ac_data: Dict) -> Dict:
        """NEW: Trajectory-based ground anomaly detection"""
        result = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'anomaly_types': [],
            'confidence': 0.0
        }
        
        phase = ac_data.get("phase", "")
        
        # Check erratic behavior
        if temporal['erratic_score'] > 0.4:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("ERRATIC_GROUND_PATH")
            result['anomaly_score'] = temporal['erratic_score']
            result['confidence'] = 0.75
        
        # Check excessive speed variance
        if temporal['speed_variance'] > 500:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("UNSTABLE_TAXI_SPEED")
            result['anomaly_score'] = max(result['anomaly_score'], 0.7)
            result['confidence'] = 0.7
        
        # Check sharp turns during taxi
        if phase == "taxi" and temporal['num_sharp_turns'] > 3:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("EXCESSIVE_MANEUVERING")
            result['anomaly_score'] = max(result['anomaly_score'], 0.75)
            result['confidence'] = 0.8
        
        return result
    
    def detect_airspace_anomaly(self, aircraft_data: Dict) -> Dict[str, Any]:
        """Detect airspace anomalies"""
        result = {
            'anomaly_detected': False,
            'anomaly_score': 0.0,
            'anomaly_types': [],
            'confidence': 0.0
        }
        
        pos = aircraft_data.get("position", {})
        phase = aircraft_data.get("phase", "")
        speed = aircraft_data.get("speed", 0)
        z = pos.get("z", 0)
        
        # Critical low altitude
        if phase == "landing" and z < 30 and z > 5:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("CRITICAL_LOW_ALTITUDE")
            result['anomaly_score'] = 0.9
            result['confidence'] = 0.85
        
        # High landing altitude
        if phase == "landing" and z > 500:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("LANDING_ALTITUDE_DEVIATION")
            result['anomaly_score'] = max(result['anomaly_score'], 0.7)
            result['confidence'] = 0.7
        
        # Low cruise altitude
        if phase == "cruise" and z < 200:
            result['anomaly_detected'] = True
            result['anomaly_types'].append("ALTITUDE_VIOLATION")
            result['anomaly_score'] = max(result['anomaly_score'], 0.8)
            result['confidence'] = 0.75
        
        return result
    
    def get_trajectory(self, ac_id: str):
        """Get trajectory for visualization"""
        return self.trajectory_tracker.get_trajectory(ac_id)
    
    def _extract_ground_features(self, data: Dict) -> np.ndarray:
        pos = data.get("position", {})
        phase_encoding = {"taxi": 0, "takeoff": 1, "landing": 2, "parked": 3}.get(data.get("phase"), 0)
        features = [pos.get("x", 0), pos.get("y", 0), data.get("speed", 0), 
                   data.get("heading", 0), phase_encoding]
        return np.array([features])
    
    def _extract_airspace_features(self, data: Dict) -> np.ndarray:
        pos = data.get("position", {})
        phase_encoding = {"taxi": 0, "takeoff": 1, "landing": 2, "parked": 3, "cruise": 4}.get(data.get("phase"), 0)
        features = [pos.get("x", 0), pos.get("y", 0), pos.get("z", 0),
                   data.get("speed", 0), data.get("heading", 0),
                   data.get("vertical_rate", 0), phase_encoding]
        return np.array([features])

# Initialize anomaly system
@st.cache_resource
def get_anomaly_system():
    return AnomalyDetectionSystem()

ANOMALY_SYSTEM = get_anomaly_system()


def run_orchestrator(aircraft_states: Dict):
    """Run orchestrator analysis with trajectory detection"""
    results = {
        'runway_status': {'runway_clear': True, 'on_runway': []},
        'clearances': {},
        'wait_instructions': [],
        'alerts': [],
        'atc_messages': {},
        'ground_anomaly_results': {},
        'airspace_anomaly_results': {}
    }
    
    # Check runway and detect anomalies
    for ac_id, ac_data in aircraft_states.items():
        ac_data_with_id = {**ac_data, 'id': ac_id}
        
        # Detect anomalies (now includes trajectory analysis)
        ground_result = ANOMALY_SYSTEM.detect_ground_anomaly(ac_data_with_id)
        airspace_result = ANOMALY_SYSTEM.detect_airspace_anomaly(ac_data_with_id)
        
        results['ground_anomaly_results'][ac_id] = ground_result
        results['airspace_anomaly_results'][ac_id] = airspace_result
        
        # Check runway occupancy
        pos = ac_data.get("position", {})
        phase = ac_data.get("phase", "")
        
        if phase in ["landing", "takeoff"] and pos.get("z", 0) < 50 and pos.get("y", 0) > 60:
            results['runway_status']['runway_clear'] = False
            results['runway_status']['on_runway'].append(ac_id)
        
        # Generate clearances
        if ground_result['anomaly_detected']:
            results['clearances'][ac_id] = "HOLD"
            alert_types = ', '.join(ground_result['anomaly_types'])
            results['alerts'].append(f"GROUND ALERT: {ac_id} - {alert_types} (Score: {ground_result['anomaly_score']:.2f})")
        elif airspace_result['anomaly_detected']:
            results['clearances'][ac_id] = "CAUTION"
            alert_types = ', '.join(airspace_result['anomaly_types'])
            results['alerts'].append(f"AIRSPACE ALERT: {ac_id} - {alert_types}")
        elif not results['runway_status']['runway_clear'] and ac_id not in results['runway_status']['on_runway']:
            results['clearances'][ac_id] = "WAIT"
        else:
            if phase == "landing":
                results['clearances'][ac_id] = "CLEAR_TO_LAND"
            elif phase == "taxi":
                results['clearances'][ac_id] = "CLEAR_TO_TAXI"
            elif phase == "takeoff":
                results['clearances'][ac_id] = "CLEAR_FOR_TAKEOFF"
            else:
                results['clearances'][ac_id] = "MAINTAIN"
        
        # Generate ATC message using Ollama
        try:
            prompt = f"""Generate a brief professional ATC radio message.

Aircraft: {ac_id}
Phase: {phase}
Speed: {ac_data.get('speed')} knots
Altitude: {pos.get('z')} ft
Clearance: {results['clearances'][ac_id]}
Runway: {'Clear' if results['runway_status']['runway_clear'] else 'Occupied'}

Generate ONLY the radio message (1-2 sentences). Use standard aviation phraseology."""
            
            response = ollama.chat(
                model="llama3.2:1b",
                messages=[{"role": "user", "content": prompt}]
            )
            results['atc_messages'][ac_id] = response["message"]["content"]
        except Exception as e:
            results['atc_messages'][ac_id] = f"{ac_id}, {results['clearances'][ac_id]}"
    
    return results


# Custom CSS
st.markdown("""
<style>
    .aircraft-card {
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid;
        margin-bottom: 0.5rem;
        background-color: #1e293b;
    }
    .anomaly-card {
        background-color: #7f1d1d !important;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.7; }
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .user-message {
        background-color: #1e40af;
        margin-left: 20%;
    }
    .assistant-message {
        background-color: #374151;
        margin-right: 20%;
    }
</style>
""", unsafe_allow_html=True)


if 'aircraft' not in st.session_state:
    st.session_state.aircraft = {}
if 'simulation_running' not in st.session_state:
    st.session_state.simulation_running = False
if 'time_step' not in st.session_state:
    st.session_state.time_step = 0
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'orchestrator_results' not in st.session_state:
    st.session_state.orchestrator_results = None


def initialize_aircraft():
    """Initialize aircraft with normal operations + ONE ANOMALY"""
    return {
        "AC101": {
            "position": {"x": 15, "y": 30, "z": 0},
            "phase": "taxi",
            "speed": 8,
            "heading": 90,
            "vertical_rate": 0,
            "target": {"x": 50, "y": 65, "z": 0},
            "color": "#3498db",
            "state": "taxiing_to_runway",
            "is_anomaly": False
        },
        "AC202": {
            "position": {"x": 80, "y": 50, "z": 300},
            "phase": "landing",
            "speed": 180,
            "heading": 270,
            "vertical_rate": -5,
            "target": {"x": 20, "y": 65, "z": 0},
            "color": "#e74c3c",
            "state": "on_approach",
            "is_anomaly": False
        },
        "AC303": {
            "position": {"x": 50, "y": 50, "z": 350},
            "phase": "cruise",
            "speed": 450,
            "heading": 180,
            "vertical_rate": 0,
            "target": {"x": 50, "y": 50, "z": 350},
            "color": "#2ecc71",
            "state": "cruising",
            "is_anomaly": False
        },
        "AC404": {
            "position": {"x": 10, "y": 10, "z": 0},
            "phase": "parked",
            "speed": 0,
            "heading": 0,
            "vertical_rate": 0,
            "target": {"x": 10, "y": 10, "z": 0},
            "color": "#f39c12",
            "state": "at_gate",
            "is_anomaly": False
        },
        "AC999": {  
            "position": {"x": 20, "y": 40, "z": 0},
            "phase": "taxi",
            "speed": 5,
            "heading": 90,
            "vertical_rate": 0,
            "target": {"x": 50, "y": 65, "z": 0},
            "color": "#ff9900", 
            "state": "erratic_taxi",
            "behavior_type": "erratic_zigzag",  
            "pattern_step": 0,
            "is_anomaly": False
        }
    }


def update_aircraft_position(ac_id: str, ac_data: Dict) -> Dict:
    """Update single aircraft position based on phase"""
    
    # === ANOMALY AIRCRAFT BEHAVIOR ===
    if ac_data.get("is_anomaly", False):
        return update_anomaly_aircraft(ac_id, ac_data)
    
    # === NORMAL AIRCRAFT BEHAVIOR ===
    pos = ac_data["position"].copy()
    phase = ac_data["phase"]
    speed = ac_data["speed"]
    target = ac_data["target"]
    state = ac_data["state"]
    vertical_rate = ac_data["vertical_rate"]
    
    if phase == "parked":
        return ac_data
    
    if phase == "taxi":
        dx = target["x"] - pos["x"]
        dy = target["y"] - pos["y"]
        dist = np.sqrt(dx**2 + dy**2)
        
        if dist > 2:
            pos["x"] += (dx / dist) * 0.3
            pos["y"] += (dy / dist) * 0.3
        else:
            if state == "taxiing_to_runway":
                phase = "takeoff"
                speed = 20
                target = {"x": 85, "y": 65, "z": 300}
                state = "taking_off"
                vertical_rate = 10
            elif state == "taxiing_to_gate":
                phase = "parked"
                speed = 0
                vertical_rate = 0
                state = "at_gate"
    
    elif phase == "takeoff":
        pos["x"] += 0.5
        pos["z"] += 1.5
        speed = min(speed + 2, 180)
        vertical_rate = 10
        
        if pos["z"] >= 300:
            phase = "cruise"
            speed = 450
            vertical_rate = 0
            state = "cruising"
            target = {"x": 50, "y": 50, "z": 350}
    
    elif phase == "landing":
        dx = target["x"] - pos["x"]
        dy = target["y"] - pos["y"]
        dist = np.sqrt(dx**2 + dy**2)
        
        if dist > 1:
            pos["x"] += (dx / dist) * 0.6
            pos["y"] += (dy / dist) * 0.6
            pos["z"] = max(pos["z"] - 1.2, 0)
            speed = max(speed - 0.5, 150)
            vertical_rate = -5
        elif pos["z"] > 0:
            pos["z"] = max(pos["z"] - 1.5, 0)
            speed = max(speed - 1, 120)
            vertical_rate = -8
        else:
            phase = "taxi"
            speed = 8
            vertical_rate = 0
            target = {"x": 15, "y": 15, "z": 0}
            state = "taxiing_to_gate"
    
    elif phase == "cruise":
        angle = (st.session_state.time_step * 0.02) % (2 * np.pi)
        pos["x"] = 50 + np.cos(angle) * 30
        pos["y"] = 50 + np.sin(angle) * 30
        vertical_rate = 0
    
    return {
        **ac_data,
        "position": pos,
        "phase": phase,
        "speed": speed,
        "vertical_rate": vertical_rate,
        "target": target,
        "state": state
    }


def update_anomaly_aircraft(ac_id: str, ac_data: Dict) -> Dict:
    """Update ANOMALY aircraft with erratic zigzag behavior"""
    pos = ac_data["position"].copy()
    pattern = ac_data.get("anomaly_pattern", "zigzag_taxi")
    step = ac_data.get("pattern_step", 0)
    
    if pattern == "zigzag_taxi":
        # Oscillate speed (unstable)
        ac_data["speed"] = 5 + 8 * np.sin(step * 0.3)
        
        # Sharp heading changes (zigzag)
        if step % 10 == 0:
            ac_data["heading"] = (ac_data["heading"] + np.random.choice([-60, -45, 45, 60])) % 360
        
        # Move in current heading direction
        heading_rad = np.radians(ac_data["heading"])
        pos["x"] += np.cos(heading_rad) * 0.4
        pos["y"] += np.sin(heading_rad) * 0.4
        
        # Keep within bounds
        pos["x"] = np.clip(pos["x"], 5, 95)
        pos["y"] = np.clip(pos["y"], 20, 75)
        
        # Occasionally cross into runway (BIG anomaly!)
        if step > 30 and step < 50:
            pos["y"] = min(pos["y"] + 0.5, 68)  # Move onto runway
        
        ac_data["pattern_step"] = step + 1
    
    ac_data["position"] = pos
    return ac_data


def draw_airport_view():
    """Draw the airport layout with aircraft positions and trajectory trails"""
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Draw runway
    runway = patches.Rectangle((0, 60), 100, 10, linewidth=2, edgecolor='white', 
                               facecolor='#34495e', label='Runway')
    ax.add_patch(runway)
    
    # Draw taxiways
    taxiway1 = patches.Rectangle((0, 20), 100, 4, linewidth=1, edgecolor='gray',
                                 facecolor='#7f8c8d', alpha=0.7)
    taxiway2 = patches.Rectangle((0, 30), 100, 4, linewidth=1, edgecolor='gray',
                                 facecolor='#7f8c8d', alpha=0.7)
    ax.add_patch(taxiway1)
    ax.add_patch(taxiway2)
    
    # Draw parking area
    parking = patches.Rectangle((5, 5), 25, 10, linewidth=1, edgecolor='white',
                               facecolor='#95a5a6', alpha=0.5, label='Parking')
    ax.add_patch(parking)
    
    # Draw trajectories first (behind aircraft)
    for ac_id, ac_data in st.session_state.aircraft.items():
        trajectory = ANOMALY_SYSTEM.get_trajectory(ac_id)
        
        if len(trajectory) > 1:
            x_traj = [s['position']['x'] for s in trajectory]
            y_traj = [s['position']['y'] for s in trajectory]
            
            # Different colors for anomaly
            traj_color = '#ff6666' if ac_data.get('is_anomaly') else ac_data['color']
            traj_alpha = 0.6 if ac_data.get('is_anomaly') else 0.3
            
            ax.plot(x_traj, y_traj, '--', color=traj_color, alpha=traj_alpha, linewidth=2)
    
    # Draw aircraft
    for ac_id, ac_data in st.session_state.aircraft.items():
        pos = ac_data["position"]
        color = ac_data["color"]
        
        # Larger marker for anomaly
        marker_size = 20 if ac_data.get('is_anomaly') else 15
        
        ax.plot(pos["x"], pos["y"], 'o', color=color, markersize=marker_size, 
               label=f'{ac_id} ({ac_data["phase"]})')
        
        heading_rad = np.radians(ac_data["heading"])
        dx = 3 * np.cos(heading_rad)
        dy = 3 * np.sin(heading_rad)
        ax.arrow(pos["x"], pos["y"], dx, dy, head_width=1.5, head_length=1, fc=color, ec=color)
        
        label_text = f'{ac_id}\n{ac_data["phase"]}\n{int(ac_data["speed"])}kts'
        if pos["z"] > 0:
            label_text += f'\n{int(pos["z"])}ft'
        if ac_data.get('is_anomaly'):
            label_text =  label_text 
        
        ax.text(pos["x"] + 4, pos["y"], label_text, fontsize=8, color='white', 
               bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
    
    ax.set_xlim(-5, 105)
    ax.set_ylim(-5, 85)
    ax.set_xlabel('X Position', color='white')
    ax.set_ylabel('Y Position', color='white')
    ax.set_title('Airport Radar View with Flight Paths', color='white', fontsize=16, fontweight='bold')
    ax.grid(True, alpha=0.3, color='white')
    ax.set_facecolor('#1a1a1a')
    fig.patch.set_facecolor('#0e0e0e')
    
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('white')
    
    ax.legend(loc='upper right', fontsize=8, facecolor='#2a2a2a', 
             edgecolor='white', labelcolor='white')
    
    return fig


def chat_with_atc(user_message: str):
    """Chat with the ATC AI"""
    aircraft_states = {}
    for ac_id, ac_data in st.session_state.aircraft.items():
        aircraft_states[ac_id] = {
            "position": ac_data["position"],
            "phase": ac_data["phase"],
            "speed": ac_data["speed"],
            "state": ac_data["state"]
        }
    
    prompt = f"""You are an ATC expert. Answer this question professionally.

Current Aircraft: {json.dumps(aircraft_states, indent=2)}

Rules: Runway y>60, Taxi 3-12kts, Landing 150-180kts, Landing alt 300→0ft, Cruise 300+ft

Question: {user_message}

Provide a clear, professional response."""
    
    try:
        response = ollama.chat(model="llama3.2:1b", messages=[{"role": "user", "content": prompt}])
        return response["message"]["content"]
    except Exception as e:
        return f"Error: {e}\n\nMake sure Ollama is running: ollama serve"




st.title("ATC Orchestrator - Trajectory Detection")
st.markdown("**Testing LLM-based ATC with Trajectory-Based Anomaly Detection**")
st.markdown("---")

# Sidebar
with st.sidebar:
    st.header("Controls")
    
    col1, col2 = st.columns(2)
    with col1:
        if st.button("▶️ Start" if not st.session_state.simulation_running else "⏸️ Pause"):
            st.session_state.simulation_running = not st.session_state.simulation_running
    with col2:
        if st.button("🔄 Reset"):
            st.session_state.aircraft = initialize_aircraft()
            st.session_state.time_step = 0
            st.session_state.orchestrator_results = None
            st.session_state.chat_history = []
            ANOMALY_SYSTEM.trajectory_tracker.clear()
            st.rerun()
    
    if st.button("Run Analysis"):
        with st.spinner("Running trajectory analysis..."):
            aircraft_states = {ac_id: {
                "position": ac["position"],
                "phase": ac["phase"],
                "speed": ac["speed"],
                "heading": ac["heading"],
                "vertical_rate": ac["vertical_rate"]
            } for ac_id, ac in st.session_state.aircraft.items()}
            
            st.session_state.orchestrator_results = run_orchestrator(aircraft_states)
            st.success("✅ Complete!")
            st.rerun()
    
    st.markdown("---")
    st.markdown(f"**Time:** {st.session_state.time_step}")
    st.markdown(f"**Status:** {'🟢 Running' if st.session_state.simulation_running else '🔴 Paused'}")
    
    st.markdown("---")
    st.markdown("### Detection Layers")
    st.markdown("""
    **1. Point-based:**
    - Wrong location
    - Speed violations
    - Altitude errors
    
    **2. Trajectory-based:**
    - Erratic paths
    - Sharp turns
    - Speed oscillations
    - Path deviations
    """)

# Initialize
if not st.session_state.aircraft:
    st.session_state.aircraft = initialize_aircraft()

# Main view
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Radar View with Flight Paths")
    fig = draw_airport_view()
    st.pyplot(fig)
    plt.close()

with col2:
    st.subheader("Aircraft Status")
    for ac_id, ac_data in st.session_state.aircraft.items():
        pos = ac_data["position"]
        
        # Get trajectory features
        temporal = ANOMALY_SYSTEM.trajectory_tracker.extract_temporal_features(ac_id)
        
        card_class = "aircraft-card anomaly-card" if ac_data.get('is_anomaly') else "aircraft-card"
        
        status_text = f"""
        <div class="{card_class}" style="border-left-color: {ac_data['color']};">
            <strong>{'⚠️ ' if ac_data.get('is_anomaly') else ''}{ac_id}</strong><br>
            Phase: {ac_data['phase']}<br>
            Speed: {int(ac_data['speed'])} kts<br>
            Heading: {int(ac_data['heading'])}°<br>
            Pos: ({int(pos['x'])}, {int(pos['y'])}, {int(pos['z'])}ft)<br>
            State: {ac_data['state']}<br>
        """
        
        if temporal['erratic_score'] > 0:
            status_text += f"""
            <hr style="margin: 0.5rem 0; border-color: #444;">
            <small>
            Erratic: {temporal['erratic_score']:.2f}<br>
            Turns: {temporal['num_sharp_turns']}<br>
            Straightness: {temporal['path_straightness']:.2f}<br>
            Speed Var: {temporal['speed_variance']:.0f}
            </small>
            """
        
        status_text += "</div>"
        st.markdown(status_text, unsafe_allow_html=True)

# Results
if st.session_state.orchestrator_results:
    st.markdown("---")
    st.subheader("Analysis Results")
    
    results = st.session_state.orchestrator_results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        runway_status = "🟢 CLEAR" if results['runway_status']['runway_clear'] else "🔴 OCCUPIED"
        st.metric("Runway", runway_status)
    with col2:
        st.metric("Clearances", len(results['clearances']))
    with col3:
        alert_count = len(results['alerts'])
        st.metric("Alerts", alert_count, delta="Critical" if alert_count > 0 else None)
    
    # Show alerts prominently
    if results['alerts']:
        st.markdown("###  Active Alerts")
        for alert in results['alerts']:
            st.error(alert)
    
    # Clearances
    st.markdown("### Clearances")
    cols = st.columns(2)
    for idx, (ac_id, clearance) in enumerate(results['clearances'].items()):
        with cols[idx % 2]:
            clearance_color = "🔴" if clearance == "HOLD" else "🟡" if clearance == "WAIT" else "🟢"
            st.markdown(f"{clearance_color} **{ac_id}**: {clearance}")
    
    # Detailed anomaly analysis
    st.markdown("###  Anomaly Detection Details")
    for ac_id in st.session_state.aircraft.keys():
        ground_result = results['ground_anomaly_results'].get(ac_id, {})
        airspace_result = results['airspace_anomaly_results'].get(ac_id, {})
        
        if ground_result.get('anomaly_detected') or airspace_result.get('anomaly_detected') or st.session_state.aircraft[ac_id].get('is_anomaly'):
            combined_result = ground_result if ground_result.get('anomaly_detected') else airspace_result
            
            with st.expander(f"{ac_id} - Anomaly Analysis", expanded=combined_result.get('anomaly_detected', False)):
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Anomaly Score", f"{combined_result.get('anomaly_score', 0):.2f}")
                with col2:
                    st.metric("Confidence", f"{combined_result.get('confidence', 0):.0%}")
                with col3:
                    st.metric("Types Detected", len(combined_result.get('anomaly_types', [])))
                
                if combined_result.get('anomaly_types'):
                    st.markdown("**Detected Anomaly Types:**")
                    for anom_type in combined_result['anomaly_types']:
                        st.markdown(f"- `{anom_type}`")
                
                # Temporal features
                if 'temporal_features' in combined_result:
                    temporal = combined_result['temporal_features']
                    st.markdown("**Trajectory Analysis:**")
                    st.json({
                        "Erratic Score": f"{temporal['erratic_score']:.3f}",
                        "Speed Variance": f"{temporal['speed_variance']:.1f}",
                        "Heading Variance": f"{temporal['heading_variance']:.1f}",
                        "Sharp Turns": temporal['num_sharp_turns'],
                        "Path Straightness": f"{temporal['path_straightness']:.2f}",
                        "Speed Change Rate": f"{temporal['speed_change_rate']:.2f}",
                        "Heading Change Rate": f"{temporal['heading_change_rate']:.2f}°"
                    })
    
    st.subheader("ATC Messages")
    for ac_id, msg in results['atc_messages'].items():
        with st.expander(f"{ac_id} - {results['clearances'].get(ac_id, 'N/A')}"):
            st.write(msg)

# Chat
st.markdown("---")
st.subheader("Ask ATC AI")

for msg in st.session_state.chat_history:
    role_class = "user-message" if msg['role'] == 'user' else "assistant-message"
    role_label = "You" if msg['role'] == 'user' else "ATC AI"
    st.markdown(f'<div class="chat-message {role_class}"><strong>{role_label}:</strong><br>{msg["content"]}</div>', 
                unsafe_allow_html=True)

user_input = st.text_input("Ask:", placeholder="e.g., 'Why is AC999 being flagged?'")
if st.button("Send") and user_input:
    st.session_state.chat_history.append({'role': 'user', 'content': user_input})
    with st.spinner("Thinking..."):
        response = chat_with_atc(user_input)
    st.session_state.chat_history.append({'role': 'assistant', 'content': response})
    st.rerun()

# Update simulation
if st.session_state.simulation_running:
    st.session_state.time_step += 1
    for ac_id in st.session_state.aircraft:
        st.session_state.aircraft[ac_id] = update_aircraft_position(ac_id, st.session_state.aircraft[ac_id])
    time.sleep(0.1)
    st.rerun()

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: gray;">
<small>ATC Orchestrator v2.0 | Trajectory-Based Anomaly Detection | Ensemble ML (IF+LOF+OCSVM)</small><br>
<small>AC999 exhibits erratic zigzag taxi behavior with runway incursions</small>
</div>
""", unsafe_allow_html=True)