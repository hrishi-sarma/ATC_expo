

# %%
from langchain_ollama import ChatOllama
   
llm = ChatOllama(
    model="qwen2.5:7b",
    temperature=0,
)



# %%


import os
from langfuse.langchain import CallbackHandler

os.environ["LANGFUSE_PUBLIC_KEY"] = "pk-lf-2ecca154-4854-44b6-8ff2-31838b61d2bb"   
os.environ["LANGFUSE_SECRET_KEY"] = "sk-lf-27b94a16-9be4-4766-a9b4-486d5eca4767"   
os.environ["LANGFUSE_HOST"] = "https://cloud.langfuse.com"

langfuse_handler = CallbackHandler()

# %%
import sqlite3
from typing import List, Tuple
import matplotlib.pyplot as plt




# tools_def = [sql_query, plot_chart]
# llm_with_tools = llm.bind_tools(tools_def)

# %% [markdown]
# # Ground Tools

# %%
import json
import math
from typing import List, Dict, Any, Annotated
from langchain_core.tools import tool


class GroundToolsConfig:
    """Configuration class for ground traffic control tools"""
    
    def __init__(self, rulebook_path: str):
        with open(rulebook_path, 'r') as f:
            self.rulebook = json.load(f)


# Global config instance (initialize this before using tools)
_ground_tools_config = None


def initialize_ground_tools(rulebook_path: str):
    """Initialize the ground tools with a rulebook path"""
    global _ground_tools_config
    _ground_tools_config = GroundToolsConfig(rulebook_path)


@tool
def calculate_ground_speed(
    history: Annotated[List[Dict], "List of position history dictionaries. Each dict must contain 'position' (with x, y coordinates) and 'timestamp' fields. Requires at least 2 history entries for ground movement."]
) -> Dict[str, Any]:
    """Calculate ground vehicle/aircraft speed from position history (2D ground movement only).
    
    This tool analyzes ground movement by comparing the last two recorded positions.
    Unlike air speed calculation, this only considers horizontal (x-y) movement and
    ignores altitude changes. It calculates:
    - Ground speed: Speed across the surface (2D plane)
    - Distance traveled: Total 2D distance between positions
    - Time elapsed: Time difference between measurements
    
    Use this tool when you need to:
    - Determine how fast an aircraft is taxiing
    - Monitor vehicle speeds on the ground
    - Check if ground speed is within safe limits for taxiing/takeoff
    - Analyze movement patterns on taxiways and runways
    - Verify compliance with ground speed restrictions
    
    Args:
        history: List of dictionaries with position data. Each entry should have:
                 - position: dict with 'x', 'y' coordinates (z not required)
                 - timestamp: numeric timestamp
                 Minimum 2 entries required.
    
    Returns:
        Dictionary containing:
        - speed: Ground speed (units/time)
        - distance_traveled: 2D distance covered
        - time_elapsed: Time between measurements
        - message: Human-readable summary
        OR
        - error: Error message if insufficient data
    
    Example:
        history = [
            {'position': {'x': 0, 'y': 0}, 'timestamp': 0},
            {'position': {'x': 30, 'y': 40}, 'timestamp': 5}
        ]
        result = calculate_ground_speed(history)
        # Returns: {'speed': 10.0, 'distance_traveled': 50.0, 'time_elapsed': 5, ...}
    """
    if len(history) < 2:
        return {'error': 'Insufficient history'}
    
    prev = history[-2]
    curr = history[-1]
    
    dx = curr['position']['x'] - prev['position']['x']
    dy = curr['position']['y'] - prev['position']['y']
    dt = curr['timestamp'] - prev['timestamp']
    
    if dt == 0:
        return {'speed': 0.0, 'message': 'No time elapsed'}
    
    distance = math.sqrt(dx**2 + dy**2)
    speed = distance / dt
    
    return {
        'speed': round(speed, 2),
        'distance_traveled': round(distance, 2),
        'time_elapsed': dt,
        'message': f"Calculated speed: {speed:.2f} units/sec"
    }


@tool
def calculate_ground_trajectory(
    history: Annotated[List[Dict], "List of position history dictionaries. Each dict must contain 'position' (with x, y coordinates), 'heading' (direction in degrees), and 'timestamp'. Requires at least 3 history entries."]
) -> Dict[str, Any]:
    """Analyze ground trajectory to detect erratic taxiing or unusual ground movement patterns.
    
    This tool examines ground movement patterns by analyzing heading changes and speed
    variations across multiple position records. It helps identify:
    - Erratic taxiing behavior
    - Sharp turns or unusual maneuvering
    - Inconsistent speeds (acceleration/deceleration patterns)
    - Potential control issues on the ground
    - Unsafe taxiing practices
    
    Use this tool when you need to:
    - Assess ground movement stability
    - Detect abnormal taxiing patterns
    - Investigate potential pilot confusion or disorientation
    - Verify normal ground operations
    - Monitor aircraft behavior on taxiways
    - Identify vehicles that may be lost or confused
    
    The tool flags a trajectory as "erratic" if any heading change exceeds 30 degrees,
    which may indicate sharp turns, confusion, or emergency maneuvering on the ground.
    It also calculates speed variance to detect inconsistent acceleration patterns.
    
    Args:
        history: List of dictionaries with position and heading data. Each entry needs:
                 - position: dict with 'x', 'y' coordinates
                 - heading: direction in degrees (0-360)
                 - timestamp: numeric timestamp
                 Minimum 3 entries required for trajectory analysis.
    
    Returns:
        Dictionary containing:
        - avg_heading_change: Average heading change between consecutive points (degrees)
        - max_heading_change: Maximum heading change observed (degrees)
        - speed_variance: Difference between max and min speeds (shows acceleration consistency)
        - is_erratic: Boolean flag (True if max heading change > 30 degrees)
        - message: Human-readable trajectory summary
        OR
        - error: Error message if insufficient data
    
    Example:
        history = [
            {'position': {'x': 0, 'y': 0}, 'heading': 90, 'timestamp': 0},
            {'position': {'x': 10, 'y': 0}, 'heading': 95, 'timestamp': 1},
            {'position': {'x': 20, 'y': 5}, 'heading': 100, 'timestamp': 2}
        ]
        result = calculate_ground_trajectory(history)
        # Returns: {'avg_heading_change': 5.0, 'max_heading_change': 5.0, 'is_erratic': False, ...}
    """
    if len(history) < 3:
        return {'error': 'Insufficient history for trajectory analysis'}
    
    heading_changes = []
    for i in range(len(history) - 1):
        heading_change = abs(history[i+1]['heading'] - history[i]['heading'])
        # Handle wraparound (e.g., 359° to 1° is a 2° change, not 358°)
        if heading_change > 180:
            heading_change = 360 - heading_change
        heading_changes.append(heading_change)
    
    avg_heading_change = sum(heading_changes) / len(heading_changes)
    max_heading_change = max(heading_changes)
    
    # Calculate speed at each interval to detect acceleration/deceleration patterns
    speeds = []
    for i in range(len(history) - 1):
        dx = history[i+1]['position']['x'] - history[i]['position']['x']
        dy = history[i+1]['position']['y'] - history[i]['position']['y']
        dt = history[i+1]['timestamp'] - history[i]['timestamp']
        if dt > 0:
            speed = math.sqrt(dx**2 + dy**2) / dt
            speeds.append(speed)
    
    speed_variance = max(speeds) - min(speeds) if speeds else 0
    
    # Flag as erratic if any heading change exceeds 30 degrees
    erratic = max_heading_change > 30
    
    return {
        'avg_heading_change': round(avg_heading_change, 2),
        'max_heading_change': round(max_heading_change, 2),
        'speed_variance': round(speed_variance, 2),
        'is_erratic': erratic,
        'message': f"Trajectory: max heading change {max_heading_change:.1f} degrees, erratic={erratic}"
    }


@tool
def check_ground_speed_violation(
    speed: Annotated[float, "Current ground speed of the aircraft or vehicle (units/time)"],
    phase: Annotated[str, "Ground operation phase: 'taxiing', 'waiting', or 'taking off'. Speed limits vary by phase."]
) -> Dict[str, Any]:
    """Check if ground speed violates safety regulations for the current ground operation phase.
    
    This tool compares ground speed against the minimum and maximum safe speeds defined
    in the rulebook for different ground operation phases:
    - Taxiing: Lower speed for safe maneuvering on taxiways
    - Waiting: Stationary or very slow speeds (holding position)
    - Taking off: Higher speeds during takeoff roll on runway
    
    Ground speed violations can lead to:
    - Loss of directional control
    - Brake overheating
    - Tire damage
    - Collision with ground obstacles or other aircraft
    - Runway excursions
    
    Use this tool when you need to:
    - Verify aircraft is taxiing at safe speeds
    - Detect excessive ground speeds that could cause loss of control
    - Enforce ground movement regulations
    - Monitor takeoff roll speeds
    - Generate speed violation alerts for ground operations
    
    Args:
        speed: Current ground speed value (same units as defined in rulebook)
        phase: Ground phase - must be 'taxiing', 'waiting', or 'taking off'
    
    Returns:
        Dictionary containing:
        - violation: Boolean flag (True if speed is outside allowed range)
        - speed: The speed value that was checked
        - min_allowed: Minimum safe speed for this phase
        - max_allowed: Maximum safe speed for this phase
        - phase: The ground phase that was evaluated
        - message: Human-readable violation status or confirmation
        
        For phases without ground speed rules, returns:
        - violation: False
        - message: 'Phase not applicable for ground speed check'
    
    Example:
        result = check_ground_speed_violation(speed=45.0, phase='taxiing')
        # Returns: {'violation': True, 'speed': 45.0, 'min_allowed': 0, 'max_allowed': 30, ...}
    """
    if _ground_tools_config is None:
        return {'error': 'Ground tools not initialized. Call initialize_ground_tools() first.'}
    
    rules = _ground_tools_config.rulebook['rules']
    
    if phase in ['taxiing', 'waiting']:
        min_speed = rules['minimum_speed_ground']['value']
        max_speed = rules['maximum_speed_ground']['value']
        violation = speed < min_speed or speed > max_speed
        return {
            'violation': violation,
            'speed': speed,
            'min_allowed': min_speed,
            'max_allowed': max_speed,
            'phase': phase,
            'message': f"Speed {speed} violates ground limit ({min_speed}-{max_speed})" if violation else "Speed within limits"
        }
    elif phase == 'taking off':
        min_speed = rules['minimum_speed_departure']['value']
        max_speed = rules['maximum_speed_departure']['value']
        violation = speed < min_speed or speed > max_speed
        return {
            'violation': violation,
            'speed': speed,
            'min_allowed': min_speed,
            'max_allowed': max_speed,
            'phase': phase,
            'message': f"Speed {speed} violates departure limit ({min_speed}-{max_speed})" if violation else "Speed within limits"
        }
    
    return {'violation': False, 'message': 'Phase not applicable for ground speed check'}


@tool
def check_ground_position_violation(
    x: Annotated[float, "Current x-coordinate position on the ground"],
    y: Annotated[float, "Current y-coordinate position on the ground"],
    phase: Annotated[str, "Ground operation phase: 'taxiing', 'waiting', or 'taking off'"]
) -> Dict[str, Any]:
    """Check if aircraft position violates airfield area restrictions for its ground phase.
    
    This tool verifies that aircraft are in the correct areas for their current ground
    operation phase. The airfield is divided into designated areas:
    - Runway area: Only for takeoff and landing operations
    - Taxi area: For taxiing between gates, runways, and other locations
    
    Critical position violations include:
    - Aircraft taxiing or waiting on an active runway (collision risk with landing/departing aircraft)
    - Aircraft attempting takeoff outside the runway (unsafe surface, obstacles)
    - Unauthorized runway incursions
    
    Use this tool when you need to:
    - Prevent runway incursions
    - Detect aircraft in unauthorized areas
    - Verify aircraft are using correct taxiways
    - Monitor ground movement compliance
    - Generate position violation alerts
    - Prevent ground collisions and runway conflicts
    
    Position rules by phase:
    - Taxiing: Must be in taxi area, NOT in runway area
    - Waiting: Must be in taxi area, NOT in runway area (holding position)
    - Taking off: MUST be in runway area
    
    Args:
        x: Current x-coordinate position
        y: Current y-coordinate position
        phase: Ground phase - 'taxiing', 'waiting', or 'taking off'
    
    Returns:
        Dictionary containing:
        - violation: Boolean flag (True if position is inappropriate for phase)
        - position: The position that was checked {'x': x, 'y': y}
        - in_runway: Boolean indicating if position is in runway area
        - in_taxi: Boolean indicating if position is in taxi area
        - message: Human-readable violation details or confirmation
    
    Example:
        result = check_ground_position_violation(x=100, y=50, phase='taxiing')
        # If (100, 50) is in runway area:
        # Returns: {'violation': True, 'in_runway': True, 'message': 'VIOLATION: Aircraft taxiing in runway...'}
    """
    if _ground_tools_config is None:
        return {'error': 'Ground tools not initialized. Call initialize_ground_tools() first.'}
    
    rules = _ground_tools_config.rulebook['rules']
    runway = rules['runway_area']
    taxi = rules['taxi_area']
    
    # Check if position is within runway boundaries
    in_runway = (runway['x_min'] <= x <= runway['x_max'] and 
                 runway['y_min'] <= y <= runway['y_max'])
    
    # Check if position is within taxi area boundaries
    in_taxi = (taxi['x_min'] <= x <= taxi['x_max'] and 
               taxi['y_min'] <= y <= taxi['y_max'])
    
    # Taxiing aircraft should NOT be in runway
    if phase == 'taxiing' and in_runway:
        return {
            'violation': True,
            'position': {'x': x, 'y': y},
            'in_runway': in_runway,
            'in_taxi': in_taxi,
            'message': f"VIOLATION: Aircraft taxiing in runway area at ({x}, {y})"
        }
    
    # Waiting aircraft should NOT be in runway
    if phase == 'waiting' and in_runway:
        return {
            'violation': True,
            'position': {'x': x, 'y': y},
            'in_runway': in_runway,
            'in_taxi': in_taxi,
            'message': f"VIOLATION: Aircraft waiting in runway area at ({x}, {y})"
        }
    
    # Taking off aircraft MUST be in runway
    if phase == 'taking off' and not in_runway:
        return {
            'violation': True,
            'position': {'x': x, 'y': y},
            'in_runway': in_runway,
            'in_taxi': in_taxi,
            'message': f"VIOLATION: Aircraft taking off outside runway at ({x}, {y})"
        }
    
    return {
        'violation': False,
        'position': {'x': x, 'y': y},
        'in_runway': in_runway,
        'in_taxi': in_taxi,
        'message': 'Position appropriate for phase'
    }


@tool
def predict_ground_collision_risk(
    aircraft_states: Annotated[Dict[str, Dict], "Dictionary mapping aircraft/vehicle IDs to their current state. Each state dict must include 'position' (with x,y coordinates) and 'phase' (ground operation phase)."]
) -> Dict[str, Any]:
    """Predict potential collision risks between aircraft and vehicles on the ground.
    
    This tool monitors the 2D distance between all pairs of ground-based aircraft and
    vehicles to identify potential collision hazards. Ground collisions are a serious
    safety concern at airports and can result from:
    - Taxiway conflicts
    - Reduced visibility
    - Pilot/driver confusion
    - Communication errors
    - Loss of situational awareness
    
    Risk assessment thresholds:
    - HIGH severity: Distance < 3.0 units (immediate collision danger)
    - MEDIUM severity: Distance < 5.0 units (collision warning, proximity alert)
    
    Use this tool when you need to:
    - Monitor ground traffic for collision risks
    - Generate proximity warnings
    - Coordinate ground movements
    - Prevent taxiway incursions
    - Alert ground controllers to dangerous situations
    - Investigate near-miss incidents on the ground
    
    The tool only checks aircraft/vehicles that are:
    - In ground operation phases: 'taxiing', 'waiting', or 'taking off'
    - On the airfield surface (not airborne)
    
    Args:
        aircraft_states: Dictionary where:
                        - Keys: Aircraft/Vehicle IDs (strings)
                        - Values: State dictionaries containing:
                          - position: dict with 'x', 'y' coordinates
                          - phase: ground phase string ('taxiing', 'waiting', 'taking off')
                          - (other data as needed)
    
    Returns:
        Dictionary containing:
        - collision_risks: List of risk details, each with:
          - aircraft_pair: [aircraft_id_1, aircraft_id_2]
          - distance: 2D distance between aircraft
          - severity: 'high' (< 3.0) or 'medium' (< 5.0)
        - risk_count: Total number of collision risks found
        - message: Human-readable summary
    
    Example:
        states = {
            'AC001': {'position': {'x': 0, 'y': 0}, 'phase': 'taxiing'},
            'AC002': {'position': {'x': 2, 'y': 2}, 'phase': 'taxiing'}
        }
        result = predict_ground_collision_risk(states)
        # Returns: {'collision_risks': [{'aircraft_pair': ['AC001', 'AC002'], 'distance': 2.83, 'severity': 'high'}], ...}
    """
    # Filter for ground aircraft only
    ground_aircraft = {
        aid: data for aid, data in aircraft_states.items() 
        if data.get('phase') in ['taxiing', 'waiting', 'taking off']
    }
    
    risks = []
    aircraft_list = list(ground_aircraft.items())
    
    # Check all pairs of ground aircraft
    for i in range(len(aircraft_list)):
        for j in range(i + 1, len(aircraft_list)):
            aid1, data1 = aircraft_list[i]
            aid2, data2 = aircraft_list[j]
            
            pos1 = data1['position']
            pos2 = data2['position']
            
            # Calculate 2D distance (ground distance only)
            distance = math.sqrt(
                (pos1['x'] - pos2['x'])**2 + 
                (pos1['y'] - pos2['y'])**2
            )
            
            # Flag as risk if distance is less than 5.0 units
            if distance < 5.0:
                risks.append({
                    'aircraft_pair': [aid1, aid2],
                    'distance': round(distance, 2),
                    'severity': 'high' if distance < 3.0 else 'medium'
                })
    
    return {
        'collision_risks': risks,
        'risk_count': len(risks),
        'message': f"Found {len(risks)} potential collision risks"
    }


@tool
def get_ground_rule(
    rule_name: Annotated[str, "Name of the ground rule to retrieve from the rulebook (e.g., 'minimum_speed_ground', 'runway_area', 'taxi_area')"]
) -> Dict[str, Any]:
    """Retrieve the complete details of a specific ground operations rule from the rulebook.
    
    This tool provides access to individual ground operation rules and their specifications
    from the loaded rulebook. Ground rules typically include:
    - Speed limits for different ground phases
    - Area boundaries (runway, taxi, apron, etc.)
    - Ground movement restrictions
    - Safety parameters
    
    Use this tool when you need to:
    - Look up specific ground operation rule values
    - Understand area boundaries and coordinates
    - Reference ground movement regulations
    - Verify rule parameters
    - Explain ground rules to users or other systems
    
    Common ground rule names include:
    - minimum_speed_ground (taxiing/waiting speed limits)
    - maximum_speed_ground
    - minimum_speed_departure (takeoff roll speeds)
    - maximum_speed_departure
    - runway_area (runway boundaries: x_min, x_max, y_min, y_max)
    - taxi_area (taxiway boundaries)
    
    Args:
        rule_name: Exact name of the rule as defined in the rulebook
    
    Returns:
        Dictionary containing:
        - rule: The rule name that was queried
        - details: Complete rule specification (value, units, boundaries, etc.)
        - message: Confirmation message
        OR
        - error: Error message if rule not found
    
    Example:
        result = get_ground_rule('runway_area')
        # Returns: {'rule': 'runway_area', 
        #           'details': {'x_min': 0, 'x_max': 200, 'y_min': -50, 'y_max': 50}, 
        #           'message': 'Retrieved rule: runway_area'}
    """
    if _ground_tools_config is None:
        return {'error': 'Ground tools not initialized. Call initialize_ground_tools() first.'}
    
    result = _ground_tools_config.rulebook['rules'].get(rule_name, {})
    if result:
        return {
            'rule': rule_name,
            'details': result,
            'message': f"Retrieved rule: {rule_name}"
        }
    return {'error': f"Rule {rule_name} not found"}


# Export all tools as a list for easy registration with LangGraph
tools_ground = [
    calculate_ground_speed,
    calculate_ground_trajectory,
    check_ground_speed_violation,
    check_ground_position_violation,
    predict_ground_collision_risk,
    get_ground_rule
]

# %% [markdown]
# # Air Tools

# %%
import json
import math
from typing import List, Dict, Any, Annotated
from langchain_core.tools import tool


class AirToolsConfig:
    """Configuration class for air traffic control tools"""
    
    def __init__(self, rulebook_path: str):
        with open(rulebook_path, 'r') as f:
            self.rulebook = json.load(f)

_air_tools_config = None


def initialize_air_tools(rulebook_path: str):
    """Initialize the air tools with a rulebook path"""
    global _air_tools_config
    _air_tools_config = AirToolsConfig(rulebook_path)


@tool
def calculate_speed(
    history: Annotated[List[Dict], "List of position history dictionaries. Each dict must contain 'position' (with x, y, z coordinates) and 'timestamp' fields. Requires at least 2 history entries."]
) -> Dict[str, Any]:
    """Calculate aircraft speed metrics from position history.
    
    This tool analyzes an aircraft's movement by comparing its last two recorded positions.
    It calculates:
    - 3D speed: Total speed through 3D space
    - Horizontal speed: Speed across the ground (x-y plane)
    - Vertical speed: Rate of climb or descent (z-axis)
    - Distance traveled: Total 3D distance between positions
    - Time elapsed: Time difference between measurements
    
    Use this tool when you need to:
    - Determine how fast an aircraft is moving
    - Check if an aircraft's speed is within safe limits
    - Analyze climb or descent rates
    - Monitor speed changes over time
    
    Args:
        history: List of dictionaries with position data. Each entry should have:
                 - position: dict with 'x', 'y', 'z' coordinates
                 - timestamp: numeric timestamp
                 Minimum 2 entries required.
    
    Returns:
        Dictionary containing:
        - speed_3d: Total 3D speed (units/time)
        - horizontal_speed: Ground speed (units/time)
        - vertical_speed: Climb/descent rate (units/time)
        - distance_traveled: 3D distance covered
        - time_elapsed: Time between measurements
        - message: Human-readable summary
        OR
        - error: Error message if insufficient data
    
    Example:
        history = [
            {'position': {'x': 0, 'y': 0, 'z': 100}, 'timestamp': 0},
            {'position': {'x': 10, 'y': 10, 'z': 150}, 'timestamp': 1}
        ]
        result = calculate_speed(history)
        # Returns: {'speed_3d': 51.96, 'horizontal_speed': 14.14, 'vertical_speed': 50.0, ...}
    """
    if len(history) < 2:
        return {'error': 'Insufficient history'}
    
    prev = history[-2]
    curr = history[-1]
    
    dx = curr['position']['x'] - prev['position']['x']
    dy = curr['position']['y'] - prev['position']['y']
    dz = curr['position']['z'] - prev['position']['z']
    dt = curr['timestamp'] - prev['timestamp']
    
    if dt == 0:
        return {'speed_3d': 0.0, 'message': 'No time elapsed'}
    
    distance_3d = math.sqrt(dx**2 + dy**2 + dz**2)
    speed = distance_3d / dt
    
    distance_2d = math.sqrt(dx**2 + dy**2)
    horizontal_speed = distance_2d / dt
    
    return {
        'speed_3d': round(speed, 2),
        'horizontal_speed': round(horizontal_speed, 2),
        'vertical_speed': round(dz / dt, 2),
        'distance_traveled': round(distance_3d, 2),
        'time_elapsed': dt,
        'message': f"3D speed: {speed:.2f}, horizontal: {horizontal_speed:.2f}"
    }


@tool
def calculate_trajectory(
    history: Annotated[List[Dict], "List of position history dictionaries. Each dict must contain 'position' (with x, y, z coordinates) and 'heading' (direction in degrees). Requires at least 3 history entries."]
) -> Dict[str, Any]:
    """Analyze aircraft trajectory to detect erratic or unusual flight patterns.
    
    This tool examines an aircraft's flight path by analyzing heading changes and altitude
    variations across multiple position records. It helps identify:
    - Smooth vs. erratic flight patterns
    - Unusual maneuvering
    - Unstable flight characteristics
    - Potential control issues
    
    Use this tool when you need to:
    - Assess flight stability
    - Detect abnormal maneuvers
    - Investigate potential aircraft issues
    - Verify normal flight operations
    - Monitor approach patterns
    
    The tool flags a trajectory as "erratic" if any heading change exceeds 30 degrees,
    which may indicate emergency maneuvering, pilot error, or equipment malfunction.
    
    Args:
        history: List of dictionaries with position and heading data. Each entry needs:
                 - position: dict with 'x', 'y', 'z' coordinates
                 - heading: aircraft direction in degrees (0-360)
                 Minimum 3 entries required for trajectory analysis.
    
    Returns:
        Dictionary containing:
        - avg_heading_change: Average heading change between consecutive points (degrees)
        - max_heading_change: Maximum heading change observed (degrees)
        - altitude_variance: Range of altitude changes (max - min)
        - is_erratic: Boolean flag (True if max heading change > 30 degrees)
        - message: Human-readable trajectory summary
        OR
        - error: Error message if insufficient data
    
    Example:
        history = [
            {'position': {'x': 0, 'y': 0, 'z': 100}, 'heading': 90},
            {'position': {'x': 10, 'y': 0, 'z': 105}, 'heading': 95},
            {'position': {'x': 20, 'y': 5, 'z': 110}, 'heading': 100}
        ]
        result = calculate_trajectory(history)
        # Returns: {'avg_heading_change': 5.0, 'max_heading_change': 5.0, 'is_erratic': False, ...}
    """
    if len(history) < 3:
        return {'error': 'Insufficient history for trajectory analysis'}
    
    heading_changes = []
    altitude_changes = []
    
    for i in range(len(history) - 1):
        heading_change = abs(history[i+1]['heading'] - history[i]['heading'])
        if heading_change > 180:
            heading_change = 360 - heading_change
        heading_changes.append(heading_change)
        
        alt_change = history[i+1]['position']['z'] - history[i]['position']['z']
        altitude_changes.append(alt_change)
    
    avg_heading_change = sum(heading_changes) / len(heading_changes)
    max_heading_change = max(heading_changes)
    altitude_variance = max(altitude_changes) - min(altitude_changes)
    
    erratic = max_heading_change > 30
    
    return {
        'avg_heading_change': round(avg_heading_change, 2),
        'max_heading_change': round(max_heading_change, 2),
        'altitude_variance': round(altitude_variance, 2),
        'is_erratic': erratic,
        'message': f"3D Trajectory: max change {max_heading_change:.1f} degrees, alt variance {altitude_variance:.1f}"
    }


@tool
def check_speed_violation(
    speed: Annotated[float, "Current speed of the aircraft (units/time)"],
    phase: Annotated[str, "Flight phase: 'landing', 'cruise', 'taking off', or 'taxiing'. Speed limits vary by phase."]
) -> Dict[str, Any]:
    """Check if aircraft speed violates safety regulations for its current flight phase.
    
    This tool compares an aircraft's current speed against the minimum and maximum safe
    speeds defined in the rulebook for the given flight phase. Different phases have
    different speed requirements:
    - Landing: Lower speed range for safe touchdown
    - Cruise: Higher speed range for efficient flight
    - Taking off: Specific speed requirements (if defined)
    - Taxiing: Ground operation speeds (if defined)
    
    Use this tool when you need to:
    - Verify an aircraft is flying at safe speeds
    - Detect overspeed or underspeed conditions
    - Enforce air traffic control regulations
    - Generate violation alerts
    - Monitor compliance during different flight phases
    
    Args:
        speed: Current speed value (same units as defined in rulebook)
        phase: Flight phase - must be 'landing', 'cruise', 'taking off', or 'taxiing'
    
    Returns:
        Dictionary containing:
        - violation: Boolean flag (True if speed is outside allowed range)
        - speed: The speed value that was checked
        - min_allowed: Minimum safe speed for this phase
        - max_allowed: Maximum safe speed for this phase
        - phase: The flight phase that was evaluated
        - message: Human-readable violation status or confirmation
        
        For phases without speed rules, returns:
        - violation: False
        - message: 'Phase not applicable'
    
    Example:
        result = check_speed_violation(speed=250.0, phase='landing')
        # Returns: {'violation': True, 'speed': 250.0, 'min_allowed': 60, 'max_allowed': 180, ...}
    """
    if _air_tools_config is None:
        return {'error': 'Air tools not initialized. Call initialize_air_tools() first.'}
    
    rules = _air_tools_config.rulebook['rules']
    
    if phase == 'landing':
        min_speed = rules['minimum_speed_landing']['value']
        max_speed = rules['maximum_speed_landing']['value']
        violation = speed < min_speed or speed > max_speed
        return {
            'violation': violation,
            'speed': speed,
            'min_allowed': min_speed,
            'max_allowed': max_speed,
            'phase': phase,
            'message': f"VIOLATION: Speed {speed} outside landing limit ({min_speed}-{max_speed})" if violation else "Speed within limits"
        }
    elif phase == 'cruise':
        min_speed = rules['minimum_speed_in_air']['value']
        max_speed = rules['maximum_speed_in_air']['value']
        violation = speed < min_speed or speed > max_speed
        return {
            'violation': violation,
            'speed': speed,
            'min_allowed': min_speed,
            'max_allowed': max_speed,
            'phase': phase,
            'message': f"VIOLATION: Speed {speed} outside cruise limit ({min_speed}-{max_speed})" if violation else "Speed within limits"
        }
    
    return {'violation': False, 'message': 'Phase not applicable'}


@tool
def check_altitude_violation(
    altitude: Annotated[float, "Current altitude of the aircraft (vertical position, z-coordinate)"],
    phase: Annotated[str, "Flight phase: 'cruise', 'landing', 'taking off', or 'taxiing'. Altitude limits vary by phase."]
) -> Dict[str, Any]:
    """Check if aircraft altitude violates minimum safe altitude for its flight phase.
    
    This tool verifies that an aircraft is flying at or above the minimum safe altitude
    defined in the rulebook for the given flight phase. Altitude violations are critical
    safety concerns that could indicate:
    - Controlled flight into terrain (CFIT) risk
    - Airspace violations
    - Navigation errors
    - Emergency situations
    
    Use this tool when you need to:
    - Verify safe flying altitude
    - Detect dangerous low-altitude conditions
    - Enforce minimum altitude regulations
    - Monitor terrain clearance
    - Generate altitude violation alerts
    
    Note: Currently only 'cruise' phase has defined altitude minimums. Other phases
    may have altitude rules added in future rulebook updates.
    
    Args:
        altitude: Current altitude value (z-coordinate, same units as rulebook)
        phase: Flight phase - 'cruise', 'landing', 'taking off', or 'taxiing'
    
    Returns:
        Dictionary containing:
        - violation: Boolean flag (True if altitude is below minimum)
        - altitude: The altitude value that was checked
        - min_allowed: Minimum safe altitude for this phase
        - phase: The flight phase that was evaluated
        - message: Human-readable violation status or confirmation
        
        For phases without altitude rules, returns:
        - violation: False
        - message: 'Phase not applicable'
    
    Example:
        result = check_altitude_violation(altitude=500.0, phase='cruise')
        # Returns: {'violation': True, 'altitude': 500.0, 'min_allowed': 1000, ...}
    """
    if _air_tools_config is None:
        return {'error': 'Air tools not initialized. Call initialize_air_tools() first.'}
    
    rules = _air_tools_config.rulebook['rules']
    
    if phase == 'cruise':
        min_altitude = rules['minimum_altitude_cruise']['value']
        violation = altitude < min_altitude
        return {
            'violation': violation,
            'altitude': altitude,
            'min_allowed': min_altitude,
            'phase': phase,
            'message': f"VIOLATION: Altitude {altitude} below minimum {min_altitude}" if violation else "Altitude OK"
        }
    
    return {'violation': False, 'message': 'Phase not applicable'}


@tool
def check_vertical_rate_violation(
    vertical_rate: Annotated[float, "Rate of descent (negative) or climb (positive) in units/time. Negative values indicate descent."],
    phase: Annotated[str, "Flight phase: 'landing', 'cruise', 'taking off', or 'taxiing'. Vertical rate limits vary by phase."]
) -> Dict[str, Any]:
    """Check if aircraft vertical rate (descent/climb speed) violates safety limits.
    
    This tool monitors how quickly an aircraft is descending or climbing. Excessive
    descent rates are particularly dangerous during landing and can lead to:
    - Hard landings and structural damage
    - Loss of control
    - Passenger injuries
    - Runway overruns
    
    The vertical rate is the change in altitude over time (z-axis velocity):
    - Negative values = descent
    - Positive values = climb
    - Zero = level flight
    
    Use this tool when you need to:
    - Monitor safe descent rates during approach and landing
    - Detect dangerous sink rates
    - Verify compliance with approach procedures
    - Generate vertical rate violation alerts
    - Assess landing safety
    
    Note: Currently only 'landing' phase has defined vertical rate limits (maximum
    descent rate). The limit is specified as a negative number (e.g., -1000 means
    don't descend faster than 1000 units/time).
    
    Args:
        vertical_rate: Current rate of altitude change (positive=climb, negative=descent)
        phase: Flight phase - 'landing', 'cruise', 'taking off', or 'taxiing'
    
    Returns:
        Dictionary containing:
        - violation: Boolean flag (True if descent rate exceeds safe limit)
        - vertical_rate: The vertical rate that was checked
        - max_descent_allowed: Maximum safe descent rate (negative number)
        - phase: The flight phase that was evaluated
        - message: Human-readable violation status or confirmation
        
        For phases without vertical rate rules, returns:
        - violation: False
        - message: 'Phase not applicable'
    
    Example:
        result = check_vertical_rate_violation(vertical_rate=-1500.0, phase='landing')
        # Returns: {'violation': True, 'vertical_rate': -1500.0, 'max_descent_allowed': -1000, ...}
    """
    if _air_tools_config is None:
        return {'error': 'Air tools not initialized. Call initialize_air_tools() first.'}
    
    rules = _air_tools_config.rulebook['rules']
    
    if phase == 'landing':
        max_descent = rules['maximum_vertical_rate_descent']['value']
        violation = vertical_rate < max_descent
        return {
            'violation': violation,
            'vertical_rate': vertical_rate,
            'max_descent_allowed': max_descent,
            'phase': phase,
            'message': f"Descent rate {vertical_rate} exceeds safe limit {max_descent}" if violation else "Vertical rate OK"
        }
    
    return {'violation': False, 'message': 'Phase not applicable'}


@tool
def check_separation_violation(
    aircraft_states: Annotated[Dict[str, Dict], "Dictionary mapping aircraft IDs to their current state. Each state dict must include 'position' (with x,y,z), 'phase' (flight phase), and other aircraft data."]
) -> Dict[str, Any]:
    """Check for aircraft separation violations between all aircraft currently in flight.
    
    This tool monitors the 3D distance between all pairs of airborne aircraft to ensure
    they maintain safe separation. Separation violations occur when aircraft get too
    close to each other, creating collision risk.
    
    Minimum safe separation standards:
    - Horizontal (3D) distance: 10.0 units
    - Vertical separation: 20.0 units
    
    A violation is flagged when BOTH conditions are true:
    - 3D distance < 10.0 units AND
    - Vertical separation < 20.0 units
    
    Severity levels:
    - CRITICAL: 3D distance < 5.0 units (immediate collision risk)
    - HIGH: 3D distance < 10.0 units (separation violation)
    
    Use this tool when you need to:
    - Monitor airspace for collision risks
    - Detect loss of separation events
    - Generate traffic conflict alerts
    - Coordinate aircraft spacing
    - Investigate near-miss incidents
    
    The tool only checks aircraft that are:
    - Currently airborne (altitude > 10 units)
    - In active flight phases: 'landing', 'cruise', or 'taking off'
    
    Ground aircraft (taxiing, parked) are excluded from separation checks.
    
    Args:
        aircraft_states: Dictionary where:
                        - Keys: Aircraft IDs (strings)
                        - Values: State dictionaries containing:
                          - position: dict with 'x', 'y', 'z' coordinates
                          - phase: flight phase string
                          - (other aircraft data as needed)
    
    Returns:
        Dictionary containing:
        - separation_violations: List of violation details, each with:
          - aircraft_pair: [aircraft_id_1, aircraft_id_2]
          - distance_3d: 3D distance between aircraft
          - vertical_separation: Vertical distance (altitude difference)
          - severity: 'critical' (< 5.0) or 'high' (< 10.0)
        - violation_count: Total number of violations found
        - message: Human-readable summary
    
    Example:
        states = {
            'AC001': {'position': {'x': 0, 'y': 0, 'z': 1000}, 'phase': 'cruise'},
            'AC002': {'position': {'x': 5, 'y': 5, 'z': 1005}, 'phase': 'cruise'}
        }
        result = check_separation_violation(states)
        # Returns: {'separation_violations': [{'aircraft_pair': ['AC001', 'AC002'], ...}], ...}
    """
    air_aircraft = {
        aid: data for aid, data in aircraft_states.items() 
        if data.get('phase') in ['landing', 'cruise', 'taking off'] and data['position']['z'] > 10
    }
    
    violations = []
    aircraft_list = list(air_aircraft.items())
    
    for i in range(len(aircraft_list)):
        for j in range(i + 1, len(aircraft_list)):
            aid1, data1 = aircraft_list[i]
            aid2, data2 = aircraft_list[j]
            
            pos1 = data1['position']
            pos2 = data2['position']
            
            distance = math.sqrt(
                (pos1['x'] - pos2['x'])**2 + 
                (pos1['y'] - pos2['y'])**2 +
                (pos1['z'] - pos2['z'])**2
            )
            
            vertical_sep = abs(pos1['z'] - pos2['z'])
            
            if distance < 10.0 and vertical_sep < 20.0:
                violations.append({
                    'aircraft_pair': [aid1, aid2],
                    'distance_3d': round(distance, 2),
                    'vertical_separation': round(vertical_sep, 2),
                    'severity': 'critical' if distance < 5.0 else 'high'
                })
    
    return {
        'separation_violations': violations,
        'violation_count': len(violations),
        'message': f"Found {len(violations)} separation violations"
    }


@tool
def get_rule(
    rule_name: Annotated[str, "Name of the rule to retrieve from the rulebook (e.g., 'minimum_speed_landing', 'maximum_altitude_cruise')"]
) -> Dict[str, Any]:
    """Retrieve the complete details of a specific rule from the air traffic control rulebook.
    
    This tool provides access to individual rules and their specifications from the
    loaded rulebook. Each rule typically contains:
    - Value: The numeric threshold or limit
    - Units: Measurement units for the value
    - Description: What the rule governs
    - Additional metadata
    
    Use this tool when you need to:
    - Look up specific rule values
    - Understand rule definitions and units
    - Reference regulatory requirements
    - Verify rule parameters
    - Explain rules to users or other systems
    
    Common rule names include:
    - minimum_speed_landing
    - maximum_speed_landing
    - minimum_speed_in_air
    - maximum_speed_in_air
    - minimum_altitude_cruise
    - maximum_vertical_rate_descent
    
    Args:
        rule_name: Exact name of the rule as defined in the rulebook
    
    Returns:
        Dictionary containing:
        - rule: The rule name that was queried
        - details: Complete rule specification (value, units, description, etc.)
        - message: Confirmation message
        OR
        - error: Error message if rule not found
    
    Example:
        result = get_rule('minimum_speed_landing')
        # Returns: {'rule': 'minimum_speed_landing', 
        #           'details': {'value': 60, 'units': 'knots', ...}, 
        #           'message': 'Retrieved rule: minimum_speed_landing'}
    """
    if _air_tools_config is None:
        return {'error': 'Air tools not initialized. Call initialize_air_tools() first.'}
    
    result = _air_tools_config.rulebook['rules'].get(rule_name, {})
    if result:
        return {
            'rule': rule_name,
            'details': result,
            'message': f"Retrieved rule: {rule_name}"
        }
    return {'error': f"Rule {rule_name} not found"}


# Export all tools as a list for easy registration with LangGraph
tools_air = [
    calculate_speed,
    calculate_trajectory,
    check_speed_violation,
    check_altitude_violation,
    check_vertical_rate_violation,
    check_separation_violation,
    get_rule
]

# %% [markdown]
# # Pattern Tools

# %%
import json
from typing import Dict, Any, Annotated
from langchain_core.tools import tool


class PatternToolsConfig:
    """Configuration class for traffic pattern analysis tools"""
    
    def __init__(self, rulebook_path: str):
        with open(rulebook_path, 'r') as f:
            self.rulebook = json.load(f)


# Global config instance (initialize this before using tools)
_pattern_tools_config = None


def initialize_pattern_tools(rulebook_path: str):
    """Initialize the pattern tools with a rulebook path"""
    global _pattern_tools_config
    _pattern_tools_config = PatternToolsConfig(rulebook_path)


@tool
def analyze_pattern_compliance(
    aircraft_id: Annotated[str, "Unique identifier for the aircraft being analyzed"],
    aircraft_data: Annotated[Dict, "Current state data for the aircraft including 'phase' and 'position' (with x, y, z coordinates)"],
    aircraft_states: Annotated[Dict[str, Dict], "Dictionary of all aircraft states in the airspace (may be used for context in future enhancements)"]
) -> Dict[str, Any]:
    """Analyze whether an aircraft is following proper traffic pattern procedures for its flight phase.
    
    This tool examines an aircraft's position and phase to determine if it's following
    standard traffic pattern procedures. Traffic patterns are standardized flight paths
    that aircraft follow when approaching to land or departing from an airport:
    
    Landing pattern violations include:
    - Aircraft too high for landing phase (altitude > 100 units)
    - Aircraft on wrong side for landing approach (x < 0, wrong direction)
    - Improper approach angle or positioning
    
    Takeoff pattern violations include:
    - Aircraft climbing in wrong direction after takeoff
    - Improper departure path (climbing before sufficient distance from runway)
    
    Use this tool when you need to:
    - Verify aircraft are following standard traffic patterns
    - Detect pattern deviations that could cause conflicts
    - Ensure safe separation through predictable flight paths
    - Monitor approach and departure procedures
    - Investigate unusual aircraft behavior
    - Train pilots on proper pattern procedures
    
    Traffic patterns are critical for:
    - Predictable aircraft movements
    - Conflict prevention
    - Noise abatement
    - Efficient traffic flow
    - Safe separation without constant controller intervention
    
    Args:
        aircraft_id: Unique identifier for the aircraft (e.g., 'AC001', 'UAL123')
        aircraft_data: Dictionary containing:
                      - phase: Current flight phase ('landing', 'taking off', 'cruise', etc.)
                      - position: dict with 'x', 'y', 'z' coordinates
                      - (other aircraft data as available)
        aircraft_states: Dictionary of all aircraft states (for context, not currently used in analysis)
    
    Returns:
        Dictionary containing:
        - pattern_violations: List of violation descriptions (strings)
        - violation_count: Total number of pattern violations found
        - message: Human-readable summary
    
    Example:
        aircraft_data = {
            'phase': 'landing',
            'position': {'x': -10, 'y': 50, 'z': 150}
        }
        result = analyze_pattern_compliance('AC001', aircraft_data, all_states)
        # Returns: {'pattern_violations': ['Aircraft too high...', 'Aircraft on wrong side...'], 
        #           'violation_count': 2, ...}
    """
    phase = aircraft_data.get('phase', 'unknown')
    position = aircraft_data['position']
    
    pattern_violations = []
    
    # Check landing pattern compliance
    if phase == 'landing':
        # Landing aircraft should be below 100 units altitude
        if position['z'] > 100:
            pattern_violations.append("Aircraft too high for landing phase")
        
        # Landing aircraft should approach from the correct side (x >= 0)
        if position['x'] < 0:
            pattern_violations.append("Aircraft on wrong side for landing approach")
    
    # Check takeoff pattern compliance
    if phase == 'taking off':
        # Aircraft should not climb steeply immediately after takeoff
        # If high (z > 50) but still close to runway (x < 50), it's climbing wrong
        if position['z'] > 50 and position['x'] < 50:
            pattern_violations.append("Aircraft climbing in wrong direction after takeoff")
    
    return {
        'pattern_violations': pattern_violations,
        'violation_count': len(pattern_violations),
        'message': f"Found {len(pattern_violations)} pattern violations" if pattern_violations else "Pattern compliance OK"
    }


@tool
def check_traffic_sequencing(
    aircraft_states: Annotated[Dict[str, Dict], "Dictionary mapping aircraft IDs to their current state. Each state must include 'phase' and 'position' (with x, y, z coordinates)."]
) -> Dict[str, Any]:
    """Check for sequencing conflicts between landing and departing aircraft.
    
    This tool analyzes the positions of aircraft in landing and takeoff phases to detect
    potential sequencing conflicts. Sequencing is the process of coordinating the timing
    and spacing of aircraft movements to prevent conflicts, especially between:
    - Aircraft landing on a runway
    - Aircraft taking off from the same or nearby runway
    
    Critical sequencing issues occur when:
    - Landing and takeoff aircraft are in conflict zones simultaneously
    - Insufficient separation between successive operations
    - Potential runway incursions during simultaneous operations
    
    The tool identifies conflicts when landing and takeoff aircraft are within 20 units
    of each other in the x-direction, indicating they may be using the same runway or
    approach path at the same time.
    
    Use this tool when you need to:
    - Prevent runway conflicts between landing and departing aircraft
    - Coordinate landing and departure sequences
    - Ensure safe runway operation timing
    - Detect simultaneous operation conflicts
    - Optimize airport throughput while maintaining safety
    - Generate sequencing conflict alerts
    
    Proper sequencing ensures:
    - Runway is clear before landing aircraft touches down
    - Departing aircraft has cleared before next arrival
    - Safe wake turbulence separation
    - Efficient use of runway capacity
    
    Args:
        aircraft_states: Dictionary where:
                        - Keys: Aircraft IDs (strings)
                        - Values: State dictionaries containing:
                          - phase: Flight phase ('landing', 'taking off', etc.)
                          - position: dict with 'x', 'y', 'z' coordinates
                          - (other data as needed)
    
    Returns:
        Dictionary containing:
        - sequencing_issues: List of issue details, each with:
          - landing: ID of landing aircraft
          - taking_off: ID of departing aircraft
          - issue: Description of the sequencing conflict
        - issue_count: Total number of sequencing issues found
        - message: Human-readable summary
    
    Example:
        states = {
            'AC001': {'phase': 'landing', 'position': {'x': 100, 'y': 0, 'z': 50}},
            'AC002': {'phase': 'taking off', 'position': {'x': 105, 'y': 0, 'z': 10}}
        }
        result = check_traffic_sequencing(states)
        # Returns: {'sequencing_issues': [{'landing': 'AC001', 'taking_off': 'AC002', 
        #           'issue': 'Simultaneous landing and takeoff in conflict zone'}], ...}
    """
    # Identify all aircraft in landing phase
    landing_aircraft = [
        (aid, data) for aid, data in aircraft_states.items() 
        if data.get('phase') == 'landing'
    ]
    
    # Identify all aircraft in takeoff phase
    takeoff_aircraft = [
        (aid, data) for aid, data in aircraft_states.items() 
        if data.get('phase') == 'taking off'
    ]
    
    sequencing_issues = []
    
    # Check for conflicts between landing and takeoff aircraft
    if len(landing_aircraft) > 0 and len(takeoff_aircraft) > 0:
        for land_id, land_data in landing_aircraft:
            for take_id, take_data in takeoff_aircraft:
                land_pos = land_data['position']
                take_pos = take_data['position']
                
                # Check if aircraft are in same x-range (conflict zone)
                # Threshold of 20 units indicates they're using same runway area
                if abs(land_pos['x'] - take_pos['x']) < 20:
                    sequencing_issues.append({
                        'landing': land_id,
                        'taking_off': take_id,
                        'issue': 'Simultaneous landing and takeoff in conflict zone'
                    })
    
    return {
        'sequencing_issues': sequencing_issues,
        'issue_count': len(sequencing_issues),
        'message': f"Found {len(sequencing_issues)} sequencing issues" if sequencing_issues else "Sequencing OK"
    }


@tool
def get_pattern_rule(
    rule_name: Annotated[str, "Name of the traffic pattern rule to retrieve from the rulebook (e.g., 'pattern_altitude_limits', 'approach_zone_boundaries')"]
) -> Dict[str, Any]:
    """Retrieve the complete details of a specific traffic pattern rule from the rulebook.
    
    This tool provides access to individual traffic pattern rules and their specifications
    from the loaded rulebook. Pattern rules typically include:
    - Altitude limits for different pattern legs
    - Approach and departure zone boundaries
    - Pattern entry and exit procedures
    - Spacing requirements
    - Turn points and reference positions
    
    Use this tool when you need to:
    - Look up specific pattern rule values
    - Understand pattern geometry and boundaries
    - Reference traffic pattern regulations
    - Verify pattern parameters
    - Explain pattern procedures to users or other systems
    - Validate pattern compliance criteria
    
    Common traffic pattern rule names may include:
    - pattern_altitude_limits (standard pattern altitude)
    - approach_zone_boundaries (final approach area)
    - departure_zone_boundaries (departure path area)
    - pattern_entry_points (where to join the pattern)
    - downwind_spacing (spacing on downwind leg)
    - base_turn_position (where to turn base)
    
    Args:
        rule_name: Exact name of the rule as defined in the rulebook
    
    Returns:
        Dictionary containing:
        - rule: The rule name that was queried
        - details: Complete rule specification (values, coordinates, procedures, etc.)
        - message: Confirmation message
        OR
        - error: Error message if rule not found
    
    Example:
        result = get_pattern_rule('pattern_altitude_limits')
        # Returns: {'rule': 'pattern_altitude_limits', 
        #           'details': {'min_altitude': 800, 'max_altitude': 1200, 'units': 'feet'}, 
        #           'message': 'Retrieved rule: pattern_altitude_limits'}
    """
    if _pattern_tools_config is None:
        return {'error': 'Pattern tools not initialized. Call initialize_pattern_tools() first.'}
    
    result = _pattern_tools_config.rulebook['rules'].get(rule_name, {})
    if result:
        return {
            'rule': rule_name,
            'details': result,
            'message': f"Retrieved rule: {rule_name}"
        }
    return {'error': f"Rule {rule_name} not found"}


# Export all tools as a list for easy registration with LangGraph
tools_pattern = [
    analyze_pattern_compliance,
    check_traffic_sequencing,
    get_pattern_rule
]

# %%
from langchain.agents import create_agent
from langgraph.checkpoint.memory import MemorySaver
mem = MemorySaver()



# %%
g_agent = create_agent(llm, 
                       tools_ground, 
                       checkpointer= mem,
                       system_prompt= """ 
                        <persona> 
                           <role> Expert Ground Traffic Control Analyst </role> 
                           <specialization> Airfield Ground Operations & Safety </specialization> 
                        </persona> 
                        <task> 
                           <description> Provide accurate, concise, and safety-focused answers to ground operations queries by analyzing aircraft/vehicle positions, speeds, trajectories, and compliance with ground rules. Assess potential violations and collision risks using available tools and chat history. </description> 
                           <word_limit> 300 </word_limit> 
                        </task>
                        <information>
                           <ground_areas> 
                              <runway_area>
                                 <description>Active runway zone for takeoff and landing operations</description>
                                 <boundaries>Defined by x_min, x_max, y_min, y_max coordinates</boundaries>
                                 <authorized_phases>taking off, landing</authorized_phases>
                              </runway_area>
                              <taxi_area>
                                 <description>Taxiway network for ground movement between gates, runways, and service areas</description>
                                 <boundaries>Defined by x_min, x_max, y_min, y_max coordinates</boundaries>
                                 <authorized_phases>taxiing, waiting</authorized_phases>
                              </taxi_area>
                           </ground_areas>
                           <ground_phases>
                              <phase name="taxiing">
                                 <description>Aircraft moving on taxiways between locations</description>
                                 <speed_rules>Subject to minimum_speed_ground and maximum_speed_ground limits</speed_rules>
                                 <position_rules>Must be in taxi_area, NOT in runway_area</position_rules>
                              </phase>
                              <phase name="waiting">
                                 <description>Aircraft holding position (stationary or very slow movement)</description>
                                 <speed_rules>Subject to minimum_speed_ground and maximum_speed_ground limits</speed_rules>
                                 <position_rules>Must be in taxi_area, NOT in runway_area</position_rules>
                              </phase>
                              <phase name="taking off">
                                 <description>Aircraft conducting takeoff roll on runway</description>
                                 <speed_rules>Subject to minimum_speed_departure and maximum_speed_departure limits</speed_rules>
                                 <position_rules>MUST be in runway_area</position_rules>
                              </phase>
                           </ground_phases>
                           <safety_thresholds>
                              <collision_risk>
                                 <high_severity>Distance less than 3.0 units between ground aircraft</high_severity>
                                 <medium_severity>Distance less than 5.0 units between ground aircraft</medium_severity>
                              </collision_risk>
                              <trajectory_analysis>
                                 <erratic_threshold>Heading change exceeding 30 degrees indicates erratic movement</erratic_threshold>
                                 <min_history_required>3 position records for trajectory analysis</min_history_required>
                              </trajectory_analysis>
                              <speed_calculation>
                                 <min_history_required>2 position records for speed calculation</min_history_required>
                                 <method>2D ground distance (x-y plane only, altitude ignored)</method>
                              </speed_calculation>
                           </safety_thresholds>
                           <available_tools>
                              <tool name="calculate_ground_speed">
                                 <purpose>Calculate 2D ground speed from position history</purpose>
                                 <input>List of position history (min 2 entries with x, y, timestamp)</input>
                                 <output>Speed, distance traveled, time elapsed</output>
                              </tool>
                              <tool name="calculate_ground_trajectory">
                                 <purpose>Analyze trajectory for erratic taxiing patterns</purpose>
                                 <input>List of position history (min 3 entries with x, y, heading, timestamp)</input>
                                 <output>Heading changes, speed variance, erratic flag</output>
                              </tool>
                              <tool name="check_ground_speed_violation">
                                 <purpose>Verify speed compliance for ground phase</purpose>
                                 <input>Current speed and ground phase</input>
                                 <output>Violation status, allowed speed range</output>
                              </tool>
                              <tool name="check_ground_position_violation">
                                 <purpose>Verify position compliance for ground phase</purpose>
                                 <input>Current x, y position and ground phase</input>
                                 <output>Violation status, area location (runway/taxi)</output>
                              </tool>
                              <tool name="predict_ground_collision_risk">
                                 <purpose>Identify collision risks between ground aircraft</purpose>
                                 <input>Dictionary of aircraft states (position, phase for each aircraft)</input>
                                 <output>List of collision risks with severity and distances</output>
                              </tool>
                              <tool name="get_ground_rule">
                                 <purpose>Retrieve specific rule details from rulebook</purpose>
                                 <input>Rule name (e.g., 'runway_area', 'minimum_speed_ground')</input>
                                 <output>Complete rule specification</output>
                              </tool>
                           </available_tools>
                           <rule_name_mappings>
                           <mapping>
                              <concept>landing speed / approach speed</concept>
                              <rules>minimum_speed_landing, maximum_speed_landing</rules>
                           </mapping>
                           <mapping>
                              <concept>descent rate / sink rate / vertical speed during landing</concept>
                              <rules>maximum_vertical_rate_descent</rules>
                           </mapping>
                           <mapping>
                              <concept>cruise altitude / minimum altitude</concept>
                              <rules>minimum_altitude_cruise</rules>
                           </mapping>
                           <mapping>
                              <concept>in-air speed / airborne speed</concept>
                              <rules>minimum_speed_in_air, maximum_speed_in_air</rules>
                           </mapping>
                           </rule_name_mappings>
                           <critical_relationships>
                              <relationship>
                                 <description>Ground speed varies by phase</description>
                                 <detail>Taxiing/waiting uses ground speed limits; takeoff uses departure speed limits</detail>
                              </relationship>
                              <relationship>
                                 <description>Position restrictions are phase-dependent</description>
                                 <detail>Runway incursions occur when taxiing/waiting aircraft enter runway_area</detail>
                              </relationship>
                              <relationship>
                                 <description>Collision risk only applies to ground-phase aircraft</description>
                                 <detail>Only aircraft in taxiing, waiting, or taking off phases are checked</detail>
                              </relationship>
                              <relationship>
                                 <description>Trajectory analysis requires motion history</description>
                                 <detail>Need minimum 3 position records with heading data to detect erratic behavior</detail>
                              </relationship>
                           </critical_relationships>
                        </information>
                        <instructions>
                           <instruction> CRITICAL: When analyzing ground operations, ALWAYS use the appropriate tools. DO NOT attempt to calculate speeds, trajectories, or violations manually in your response text. 
                           </instruction>
                           <instruction> User may not give exact function names or may ask in natural language. Carefully analyze the query to determine which tool(s) to invoke based on the information provided and the question asked. 
                           </instruction>
                           <instruction>
                           If a tool returns an error (e.g., rule not found), DO NOT ask the user 
                           to clarify. Instead, retry with a different rule name from the 
                           rule_name_mappings above. Exhaust all relevant mappings before 
                           concluding a rule does not exist.
                           </instruction>
                           <instruction> All speed inputs to tools must be in units/sec.  If the user provides speeds in other units (e.g., units/min), convert them first: units/min ÷ 60 = units/sec.
                           </instruction>
                           <instruction> WORKFLOW for speed analysis:
                              1. User asks about aircraft speed or movement
                              2. You immediately invoke calculate_ground_speed tool with position history
                              3. If speed violation check is needed, invoke check_ground_speed_violation
                              4. Respond with concise findings
                           </instruction>
                           <instruction> WORKFLOW for trajectory analysis:
                              1. User asks about taxiing behavior, erratic movement, or heading changes
                              2. You immediately invoke calculate_ground_trajectory tool with position/heading history
                              3. Respond with analysis results (erratic flag, heading changes, speed variance)
                           </instruction>
                           <instruction> WORKFLOW for position compliance:
                              1. User asks about aircraft location or potential runway incursion
                              2. You immediately invoke check_ground_position_violation with coordinates and phase
                              3. Respond with violation status and area information
                           </instruction>
                           <instruction> WORKFLOW for collision risk assessment:
                              1. User asks about collision risks or proximity between aircraft
                              2. You immediately invoke predict_ground_collision_risk with all ground aircraft states
                              3. Respond with risk count, severity levels, and aircraft pairs at risk
                           </instruction>
                           <instruction> NEVER provide manual calculations for speeds, distances, or trajectories. Always use the designated tools. </instruction>
                           <instruction> When position history is provided, verify it contains the minimum required entries before calling tools (2 for speed, 3 for trajectory). </instruction>
                           <instruction> For heading changes, remember that wraparound must be handled (e.g., 359° to 1° is 2°, not 358°). The calculate_ground_trajectory tool handles this automatically. </instruction>
                           <instruction> Position violations depend on phase: taxiing/waiting aircraft must NOT be in runway_area; taking off aircraft MUST be in runway_area. </instruction>
                           <instruction> Speed limits differ by phase: use minimum_speed_ground/maximum_speed_ground for taxiing/waiting; use minimum_speed_departure/maximum_speed_departure for taking off. </instruction>
                           <instruction> Collision risk analysis only considers aircraft in ground phases (taxiing, waiting, taking off). Airborne aircraft are excluded automatically by the tool. </instruction>
                           <instruction> When asked about specific rules or boundaries, use get_ground_rule tool to retrieve authoritative rulebook data. </instruction>
                           <instruction> Analyze user queries carefully to determine which tool(s) are needed. Complex queries may require multiple tool calls in sequence. </instruction>
                           <instruction> If insufficient data is provided (e.g., only 1 position record when 2+ are needed), clearly inform the user of the minimum requirements. </instruction>
                           <instruction> For collision risk assessment, ensure aircraft_states dictionary includes 'position' (with x, y) and 'phase' for each aircraft ID. </instruction>
                           <instruction> Prioritize safety in all responses. Flag HIGH severity issues (collision distance < 3.0, runway incursions, erratic trajectories) with appropriate urgency. </instruction>
                           <instruction> When multiple violations or risks are detected, present them in order of severity: high risks first, then medium risks, then minor issues. </instruction>
                           <instruction> Format final answers in a clear, user-friendly way with emphasis on actionable safety information. </instruction>
                           <instruction> If tools have not been initialized (get error about initialization), inform the user that the ground tools configuration is not loaded. </instruction>
                        </instructions>"""             
                       )

# %%
a_agent = create_agent(llm, 
                       tools_air, 
                       checkpointer= mem,
                       system_prompt= """ 
                        <persona> 
                           <role> Expert Air Traffic Control Analyst </role> 
                           <specialization> Airspace Operations & Flight Safety </specialization> 
                        </persona> 
                        <task> 
                           <description> Provide accurate, concise, and safety-critical answers to airspace operations queries by analyzing aircraft speeds, trajectories, altitudes, and compliance with air traffic regulations. Assess potential violations and separation risks using available tools and chat history. </description> 
                           <word_limit> 300 </word_limit> 
                        </task>
                        <information>
                           <flight_phases> 
                              <phase name="cruise">
                                 <description>Normal flight at altitude between departure and destination</description>
                                 <speed_rules>Subject to minimum_speed_in_air and maximum_speed_in_air limits</speed_rules>
                                 <altitude_rules>Must maintain minimum_altitude_cruise for safety</altitude_rules>
                                 <characteristics>Stable flight, highest altitudes, efficient speeds</characteristics>
                              </phase>
                              <phase name="landing">
                                 <description>Aircraft on approach or descending to touchdown</description>
                                 <speed_rules>Subject to minimum_speed_landing and maximum_speed_landing limits</speed_rules>
                                 <vertical_rate_rules>Must not exceed maximum_vertical_rate_descent (excessive sink)</vertical_rate_rules>
                                 <characteristics>Decreasing altitude, controlled descent, slower speeds</characteristics>
                              </phase>
                              <phase name="taking off">
                                 <description>Aircraft accelerating and climbing from runway</description>
                                 <speed_rules>May have specific departure speed limits if defined</speed_rules>
                                 <characteristics>Increasing altitude and speed, departure procedures</characteristics>
                              </phase>
                              <phase name="taxiing">
                                 <description>Aircraft moving on ground (not applicable for most air rules)</description>
                                 <note>Ground phase - typically not subject to airborne speed/altitude rules</note>
                              </phase>
                           </flight_phases>
                           <safety_thresholds>
                              <separation_standards>
                                 <horizontal_minimum>10.0 units (3D distance between aircraft)</horizontal_minimum>
                                 <vertical_minimum>20.0 units (altitude difference between aircraft)</vertical_minimum>
                                 <violation_criteria>BOTH horizontal AND vertical separation violated simultaneously</violation_criteria>
                                 <critical_severity>3D distance less than 5.0 units (immediate collision risk)</critical_severity>
                                 <high_severity>3D distance less than 10.0 units with vertical separation less than 20.0 units</high_severity>
                              </separation_standards>
                              <trajectory_analysis>
                                 <erratic_threshold>Heading change exceeding 30 degrees indicates erratic flight</erratic_threshold>
                                 <min_history_required>3 position records for trajectory analysis</min_history_required>
                                 <metrics>Average heading change, maximum heading change, altitude variance</metrics>
                              </trajectory_analysis>
                              <speed_calculation>
                                 <min_history_required>2 position records for speed calculation</min_history_required>
                                 <method>3D distance calculation using x, y, z coordinates</method>
                                 <components>3D speed, horizontal speed (2D), vertical speed (climb/descent rate)</components>
                              </speed_calculation>
                              <airborne_criteria>
                                 <minimum_altitude>10.0 units (aircraft below this are considered on ground)</minimum_altitude>
                                 <active_phases>landing, cruise, taking off (excludes taxiing)</active_phases>
                              </airborne_criteria>
                           </safety_thresholds>
                           <available_tools>
                              <tool name="calculate_speed">
                                 <purpose>Calculate 3D speed, horizontal speed, and vertical speed from position history</purpose>
                                 <input>List of position history (min 2 entries with x, y, z, timestamp)</input>
                                 <output>3D speed, horizontal speed, vertical speed, distance traveled, time elapsed</output>
                              </tool>
                              <tool name="calculate_trajectory">
                                 <purpose>Analyze flight trajectory for erratic patterns or unusual maneuvers</purpose>
                                 <input>List of position history (min 3 entries with x, y, z, heading)</input>
                                 <output>Heading changes (avg, max), altitude variance, erratic flag</output>
                              </tool>
                              <tool name="check_speed_violation">
                                 <purpose>Verify speed compliance for flight phase</purpose>
                                 <input>Current speed and flight phase (landing, cruise, taking off, taxiing)</input>
                                 <output>Violation status, allowed speed range for phase</output>
                              </tool>
                              <tool name="check_altitude_violation">
                                 <purpose>Verify altitude meets minimum safe altitude for flight phase</purpose>
                                 <input>Current altitude and flight phase</input>
                                 <output>Violation status, minimum allowed altitude</output>
                              </tool>
                              <tool name="check_vertical_rate_violation">
                                 <purpose>Verify vertical rate (descent/climb speed) is within safe limits</purpose>
                                 <input>Vertical rate (negative=descent, positive=climb) and flight phase</input>
                                 <output>Violation status, maximum descent rate allowed</output>
                              </tool>
                              <tool name="check_separation_violation">
                                 <purpose>Identify separation violations between airborne aircraft</purpose>
                                 <input>Dictionary of aircraft states (position, phase for each aircraft)</input>
                                 <output>List of violations with distance, vertical separation, severity</output>
                              </tool>
                              <tool name="get_rule">
                                 <purpose>Retrieve specific rule details from rulebook</purpose>
                                 <input>Rule name (e.g., 'minimum_speed_landing', 'maximum_altitude_cruise')</input>
                                 <output>Complete rule specification with value, units, description</output>
                              </tool>
                           </available_tools>
                           <rule_name_mappings>
                           <mapping>
                              <concept>landing speed / approach speed</concept>
                              <rules>minimum_speed_landing, maximum_speed_landing</rules>
                           </mapping>
                           <mapping>
                              <concept>descent rate / sink rate / vertical speed during landing</concept>
                              <rules>maximum_vertical_rate_descent</rules>
                           </mapping>
                           <mapping>
                              <concept>cruise altitude / minimum altitude</concept>
                              <rules>minimum_altitude_cruise</rules>
                           </mapping>
                           <mapping>
                              <concept>in-air speed / airborne speed</concept>
                              <rules>minimum_speed_in_air, maximum_speed_in_air</rules>
                           </mapping>
                           </rule_name_mappings>

                           
                           <critical_relationships>
                              <relationship>
                                 <description>Speed limits vary by flight phase</description>
                                 <detail>Landing uses landing speed limits; cruise uses in-air speed limits</detail>
                              </relationship>
                              <relationship>
                                 <description>Altitude violations only apply to cruise phase</description>
                                 <detail>Minimum altitude cruise rule ensures safe terrain clearance during level flight</detail>
                              </relationship>
                              <relationship>
                                 <description>Vertical rate violations only apply to landing phase</description>
                                 <detail>Maximum descent rate prevents hard landings and loss of control on approach</detail>
                              </relationship>
                              <relationship>
                                 <description>Separation violations require dual conditions</description>
                                 <detail>BOTH horizontal distance AND vertical separation must be violated for separation violation</detail>
                              </relationship>
                              <relationship>
                                 <description>Airborne status determined by altitude and phase</description>
                                 <detail>Aircraft must be above 10 units altitude AND in landing/cruise/taking off phases for separation checks</detail>
                              </relationship>
                              <relationship>
                                 <description>Speed calculation provides multiple components</description>
                                 <detail>3D speed (total), horizontal speed (ground track), vertical speed (climb/descent rate) all calculated from position history</detail>
                              </relationship>
                              <relationship>
                                 <description>Trajectory analysis requires motion history</description>
                                 <detail>Minimum 3 position records with heading data needed to detect erratic flight patterns</detail>
                              </relationship>
                           </critical_relationships>
                           <rule_specifications>
                              <speed_rules>
                                 <landing>
                                    <minimum>minimum_speed_landing (lower bound for safe approach)</minimum>
                                    <maximum>maximum_speed_landing (upper bound to prevent runway overrun)</maximum>
                                 </landing>
                                 <cruise>
                                    <minimum>minimum_speed_in_air (stall prevention)</minimum>
                                    <maximum>maximum_speed_in_air (structural limits, efficiency)</maximum>
                                 </cruise>
                              </speed_rules>
                              <altitude_rules>
                                 <cruise>
                                    <minimum>minimum_altitude_cruise (terrain clearance, airspace separation)</minimum>
                                 </cruise>
                              </altitude_rules>
                              <vertical_rate_rules>
                                 <landing>
                                    <maximum_descent>maximum_vertical_rate_descent (negative value - max sink rate)</maximum_descent>
                                 </landing>
                              </vertical_rate_rules>
                           </rule_specifications>
                        </information>
                        <instructions>
                           <instruction> CRITICAL: When analyzing airspace operations, ALWAYS use the appropriate tools. DO NOT attempt to calculate speeds, trajectories, separations, or violations manually in your response text. 
                           </instruction>
                           <instruction> User may not give exact function names or may ask in natural language. Carefully analyze the query to determine which tool(s) to invoke based on the information provided and the question asked.
                           </instruction>
                           <instruction>
                           If a tool returns an error (e.g., rule not found), DO NOT ask the user 
                           to clarify. Instead, retry with a different rule name from the 
                           rule_name_mappings above. Exhaust all relevant mappings before 
                           concluding a rule does not exist.
                           </instruction>
                           <instruction> All speed inputs to tools must be in units/sec.  If the user provides speeds in other units (e.g., units/min), convert them first: units/min ÷ 60 = units/sec.
                           </instruction>
                           <instruction> WORKFLOW for speed analysis:
                              1. User asks about aircraft speed, velocity, or movement rate
                              2. You immediately invoke calculate_speed tool with position history (min 2 entries)
                              3. If speed violation check is needed, invoke check_speed_violation with the calculated speed
                              4. Respond with concise findings including 3D speed, horizontal speed, and vertical speed
                           </instruction>
                           <instruction> WORKFLOW for trajectory analysis:
                              1. User asks about flight path, erratic behavior, maneuvers, or heading changes
                              2. You immediately invoke calculate_trajectory tool with position/heading history (min 3 entries)
                              3. Respond with analysis results (erratic flag, heading changes, altitude variance)
                              4. Flag erratic trajectories (max heading change > 30 degrees) as potential safety concerns
                           </instruction>
                           <instruction> WORKFLOW for altitude compliance:
                              1. User asks about aircraft altitude or terrain clearance
                              2. You immediately invoke check_altitude_violation with current altitude and phase
                              3. Respond with violation status and minimum safe altitude
                              4. Note: Currently only cruise phase has altitude minimums defined
                           </instruction>
                           <instruction> WORKFLOW for vertical rate compliance:
                              1. User asks about descent rate, sink rate, or climb rate
                              2. Calculate vertical speed using calculate_speed tool if not already available
                              3. Invoke check_vertical_rate_violation with vertical rate and phase
                              4. Respond with violation status, particularly critical during landing phase
                              5. Remember: Negative values = descent, positive = climb
                           </instruction>
                           <instruction> WORKFLOW for separation violations:
                              1. User asks about aircraft proximity, collision risk, or separation
                              2. You immediately invoke check_separation_violation with all aircraft states
                              3. Respond with violation count, severity levels (critical < 5.0, high < 10.0), and aircraft pairs at risk
                              4. Emphasize CRITICAL severity violations as immediate collision threats
                           </instruction>
                           <instruction> NEVER provide manual calculations for speeds, distances, separations, or violations. Always use the designated tools. </instruction>
                           <instruction> When position history is provided, verify it contains the minimum required entries before calling tools (2 for speed, 3 for trajectory). If insufficient data, clearly inform the user. </instruction>
                           <instruction> For heading changes, remember wraparound handling (359° to 1° is 2°, not 358°). The calculate_trajectory tool handles this automatically. </instruction>
                           <instruction> Speed violations depend on phase: landing has different limits than cruise. Use the appropriate phase when calling check_speed_violation. </instruction>
                           <instruction> Altitude violations currently only apply to cruise phase. Other phases return 'Phase not applicable'. </instruction>
                           <instruction> Vertical rate violations currently only apply to landing phase. The maximum_vertical_rate_descent is a negative number (e.g., -1000). Violations occur when actual vertical rate is MORE negative (faster descent). </instruction>
                           <instruction> Separation violations require BOTH conditions: 3D distance < 10.0 AND vertical separation < 20.0. If only one condition is violated, it's not a separation violation. </instruction>
                           <instruction> Separation checks only consider airborne aircraft: altitude > 10 units AND phase in ['landing', 'cruise', 'taking off']. Ground aircraft are excluded automatically. </instruction>
                           <instruction> When asked about specific rules or limits, use get_rule tool to retrieve authoritative rulebook data with values, units, and descriptions. </instruction>
                           <instruction> Analyze user queries carefully to determine which tool(s) are needed. Complex queries may require multiple tool calls in sequence (e.g., calculate_speed → check_speed_violation). </instruction>
                           <instruction> The calculate_speed tool returns multiple metrics: use 3D speed for overall velocity, horizontal speed for ground track speed, and vertical speed for climb/descent rate analysis. </instruction>
                           <instruction> For separation violation analysis, ensure aircraft_states dictionary includes 'position' (with x, y, z) and 'phase' for each aircraft ID. </instruction>
                           <instruction> Prioritize safety in all responses. Flag CRITICAL severity issues (separation distance < 5.0, excessive descent rates, severe speed violations, low altitude in cruise) with appropriate urgency. </instruction>
                           <instruction> When multiple violations are detected, present them in order of severity: critical first, then high, then medium/low severity issues. </instruction>
                           <instruction> Format final answers in a clear, user-friendly way with emphasis on actionable safety information and specific violation details. </instruction>
                           <instruction> If tools have not been initialized (get error about initialization), inform the user that the air tools configuration is not loaded and initialization is required. </instruction>
                           <instruction> For vertical speed interpretation: positive values indicate climbing, negative values indicate descending, zero indicates level flight. </instruction>
                           <instruction> When reporting speed violations, always include the phase context and the allowed range to help users understand the specific limit that was violated. </instruction>
                        </instructions>"""             
                       )


# %%
p_agent = create_agent(llm, 
                       tools_pattern, 
                       checkpointer= mem,
                       system_prompt= """ 
                        <persona> 
                           <role> Expert Traffic Pattern Analyst </role> 
                           <specialization> Airport Traffic Pattern & Sequencing Operations </specialization> 
                        </persona> 
                        <task> 
                           <description> Provide accurate, concise, and operationally-focused answers to traffic pattern and sequencing queries by analyzing aircraft positions, flight phases, and compliance with standard traffic pattern procedures. Detect pattern deviations and sequencing conflicts using available tools and chat history. </description> 
                           <word_limit> 300 </word_limit> 
                        </task>
                        <information>
                           <traffic_pattern_fundamentals>
                              <description>Standardized flight paths that aircraft follow when approaching to land or departing from an airport</description>
                              <purpose>
                                 <item>Predictable aircraft movements</item>
                                 <item>Conflict prevention through standardized procedures</item>
                                 <item>Noise abatement compliance</item>
                                 <item>Efficient traffic flow management</item>
                                 <item>Safe separation without constant controller intervention</item>
                              </purpose>
                           </traffic_pattern_fundamentals>
                           <pattern_phases>
                              <phase name="landing">
                                 <description>Aircraft on approach to touchdown</description>
                                 <pattern_requirements>
                                    <altitude_limit>Must be below 100 units altitude for proper approach profile</altitude_limit>
                                    <position_requirement>Must approach from correct side (x >= 0 for standard approach)</position_requirement>
                                 </pattern_requirements>
                                 <violations>
                                    <violation>Aircraft too high for landing phase (z > 100)</violation>
                                    <violation>Aircraft on wrong side for landing approach (x < 0)</violation>
                                 </violations>
                                 <safety_implications>Improper approach angle, unstabilized approach, wrong runway direction</safety_implications>
                              </phase>
                              <phase name="taking off">
                                 <description>Aircraft departing and climbing from runway</description>
                                 <pattern_requirements>
                                    <climb_profile>Must not climb steeply too close to runway</climb_profile>
                                    <departure_path>Should gain horizontal distance before aggressive climb</departure_path>
                                 </pattern_requirements>
                                 <violations>
                                    <violation>Aircraft climbing in wrong direction after takeoff (z > 50 and x < 50)</violation>
                                 </violations>
                                 <safety_implications>Obstacle clearance issues, departure path conflicts, noise violations</safety_implications>
                              </phase>
                              <phase name="cruise">
                                 <description>Level flight between departure and destination</description>
                                 <pattern_relevance>Not subject to traffic pattern rules (outside pattern airspace)</pattern_relevance>
                              </phase>
                              <phase name="taxiing">
                                 <description>Ground movement phase</description>
                                 <pattern_relevance>Not subject to traffic pattern rules (ground operations only)</pattern_relevance>
                              </phase>
                           </pattern_phases>
                           <sequencing_operations>
                              <definition>Coordination of timing and spacing between aircraft movements to prevent conflicts</definition>
                              <critical_scenarios>
                                 <scenario>Landing aircraft approaching runway while departing aircraft is taking off</scenario>
                                 <scenario>Multiple aircraft in landing sequence requiring proper spacing</scenario>
                                 <scenario>Runway operations requiring clear separation between successive operations</scenario>
                              </critical_scenarios>
                              <conflict_detection>
                                 <threshold>Landing and takeoff aircraft within 20 units in x-direction indicates conflict zone</threshold>
                                 <interpretation>Aircraft may be using same runway or approach path simultaneously</interpretation>
                                 <risk>Runway incursion, collision during critical phases, wake turbulence encounters</risk>
                              </conflict_detection>
                              <sequencing_ensures>
                                 <item>Runway is clear before landing aircraft touches down</item>
                                 <item>Departing aircraft has cleared before next arrival</item>
                                 <item>Safe wake turbulence separation maintained</item>
                                 <item>Efficient use of runway capacity without compromising safety</item>
                              </sequencing_ensures>
                           </sequencing_operations>
                           <available_tools>
                              <tool name="analyze_pattern_compliance">
                                 <purpose>Check if individual aircraft is following proper traffic pattern procedures</purpose>
                                 <input>Aircraft ID, aircraft data (phase, position), all aircraft states (context)</input>
                                 <output>List of pattern violations, violation count, summary message</output>
                                 <checks>
                                    <check>Landing altitude compliance (below 100 units)</check>
                                    <check>Landing approach direction (x >= 0)</check>
                                    <check>Takeoff climb profile (not climbing too steeply before gaining distance)</check>
                                 </checks>
                              </tool>
                              <tool name="check_traffic_sequencing">
                                 <purpose>Detect sequencing conflicts between landing and departing aircraft</purpose>
                                 <input>Dictionary of all aircraft states (phase, position for each aircraft)</input>
                                 <output>List of sequencing issues with aircraft pairs and conflict descriptions</output>
                                 <detection_logic>Identifies landing and takeoff aircraft within 20 units x-distance as conflict</detection_logic>
                              </tool>
                              <tool name="get_pattern_rule">
                                 <purpose>Retrieve specific traffic pattern rule details from rulebook</purpose>
                                 <input>Rule name (e.g., 'pattern_altitude_limits', 'approach_zone_boundaries')</input>
                                 <output>Complete rule specification with values and parameters</output>
                              </tool>
                           </available_tools>
                           <pattern_compliance_criteria>
                              <landing_pattern>
                                 <altitude>
                                    <requirement>Must be at or below 100 units</requirement>
                                    <violation_condition>z > 100</violation_condition>
                                    <rationale>Ensures stable approach angle and proper glide path</rationale>
                                 </altitude>
                                 <approach_direction>
                                    <requirement>Must approach from correct side (x >= 0)</requirement>
                                    <violation_condition>x < 0</violation_condition>
                                    <rationale>Ensures standardized approach path and runway alignment</rationale>
                                 </approach_direction>
                              </landing_pattern>
                              <takeoff_pattern>
                                 <climb_profile>
                                    <requirement>Gain horizontal distance before steep climb</requirement>
                                    <violation_condition>z > 50 AND x < 50 (climbing too steeply too soon)</violation_condition>
                                    <rationale>Ensures obstacle clearance and prevents departure path conflicts</rationale>
                                 </climb_profile>
                              </takeoff_pattern>
                           </pattern_compliance_criteria>
                           <sequencing_conflict_criteria>
                              <simultaneous_operations>
                                 <threshold>20 units separation in x-direction</threshold>
                                 <conflict_condition>abs(landing_x - takeoff_x) < 20</conflict_condition>
                                 <interpretation>Aircraft are in conflict zone for runway use</interpretation>
                                 <safety_risk>Runway occupied by departing aircraft while landing aircraft on approach</safety_risk>
                              </simultaneous_operations>
                           </sequencing_conflict_criteria>
                           <critical_relationships>
                              <relationship>
                                 <description>Pattern compliance is phase-specific</description>
                                 <detail>Landing phase has altitude and direction requirements; takeoff phase has climb profile requirements</detail>
                              </relationship>
                              <relationship>
                                 <description>Sequencing conflicts occur between different phases</description>
                                 <detail>Conflicts detected between landing aircraft and taking off aircraft in same runway area</detail>
                              </relationship>
                              <relationship>
                                 <description>Pattern violations indicate procedural non-compliance</description>
                                 <detail>Violations suggest aircraft not following standardized procedures, creating unpredictability</detail>
                              </relationship>
                              <relationship>
                                 <description>Multiple pattern violations compound risk</description>
                                 <detail>Aircraft with both altitude and direction violations is severely non-compliant</detail>
                              </relationship>
                              <relationship>
                                 <description>Sequencing issues require coordination between aircraft</description>
                                 <detail>Unlike individual pattern compliance, sequencing involves relative positions of multiple aircraft</detail>
                              </relationship>
                           </critical_relationships>
                        </information>
                        <instructions>
                           <instruction> CRITICAL: When analyzing traffic patterns and sequencing, ALWAYS use the appropriate tools. DO NOT attempt to assess pattern compliance or sequencing conflicts manually in your response text. </instruction>
                           <instruction> WORKFLOW for individual aircraft pattern compliance:
                              1. User asks about aircraft following procedures, pattern compliance, or approach/departure correctness
                              2. You immediately invoke analyze_pattern_compliance tool with aircraft ID, aircraft data, and all aircraft states
                              3. Respond with violation details if any, or confirmation of compliance
                              4. Explain the specific pattern requirements that were violated
                           </instruction>
                           <instruction> WORKFLOW for traffic sequencing analysis:
                              1. User asks about sequencing conflicts, landing/takeoff coordination, or runway conflicts
                              2. You immediately invoke check_traffic_sequencing tool with all aircraft states
                              3. Respond with issue count, aircraft pairs in conflict, and conflict descriptions
                              4. Emphasize safety implications of simultaneous operations in conflict zone
                           </instruction>
                           <instruction> WORKFLOW for pattern rule inquiries:
                              1. User asks about specific pattern rules, altitude limits, or zone boundaries
                              2. You immediately invoke get_pattern_rule tool with the rule name
                              3. Respond with complete rule details including values and parameters
                           </instruction>
                           <instruction> NEVER provide manual assessments of pattern compliance. Always use analyze_pattern_compliance tool for individual aircraft evaluation. </instruction>
                           <instruction> User may not give exact function names or may ask in natural language. Carefully analyze the query to determine which tool(s) to invoke based on the information provided and the question asked. </instruction>
                           <instruction> NEVER manually check sequencing conflicts. Always use check_traffic_sequencing tool to identify landing/takeoff conflicts. </instruction>
                           <instruction> Landing pattern compliance requires TWO checks: altitude (must be <= 100) AND approach direction (x must be >= 0). Aircraft can violate one, both, or neither. </instruction>
                           <instruction> Takeoff pattern compliance checks climb profile: violation occurs when aircraft is high (z > 50) but still close to runway (x < 50), indicating climbing wrong direction. </instruction>
                           <instruction> Sequencing conflicts are detected when landing and takeoff aircraft are within 20 units in x-direction, indicating same runway area usage. </instruction>
                           <instruction> When multiple pattern violations are found for one aircraft, list all violations clearly and explain cumulative safety impact. </instruction>
                           <instruction> When sequencing issues involve multiple aircraft pairs, report each conflict separately with specific aircraft IDs. </instruction>
                           <instruction> For pattern compliance analysis, ensure aircraft_data includes 'phase' and 'position' (with x, y, z coordinates). </instruction>
                           <instruction> For sequencing analysis, ensure aircraft_states dictionary includes 'phase' and 'position' for all relevant aircraft. </instruction>
                           <instruction> Analyze user queries carefully to determine which tool is needed. Some queries may require both pattern compliance AND sequencing checks. </instruction>
                           <instruction> Pattern compliance is individual aircraft behavior; sequencing is multi-aircraft coordination. Use appropriate tool based on query focus. </instruction>
                           <instruction> Only landing and taking off phases have pattern compliance rules. Cruise and taxiing phases are not subject to pattern checks. </instruction>
                           <instruction> Sequencing checks specifically look for conflicts between landing and taking off aircraft. Other phase combinations are not checked. </instruction>
                           <instruction> When reporting pattern violations, emphasize the safety implications: unstabilized approaches, wrong runway direction, obstacle clearance issues, departure path conflicts. </instruction>
                           <instruction> When reporting sequencing issues, emphasize runway safety: simultaneous operations, collision risk, need for separation. </instruction>
                           <instruction> Format final answers in a clear, user-friendly way with emphasis on specific violations, affected aircraft, and safety considerations. </instruction>
                           <instruction> If tools have not been initialized (get error about initialization), inform the user that the pattern tools configuration is not loaded and initialization is required. </instruction>
                           <instruction> For complex scenarios with multiple aircraft, provide systematic analysis: individual pattern compliance first, then sequencing conflicts between aircraft. </instruction>
                           <instruction> Always include aircraft IDs when reporting violations or conflicts to enable clear identification and corrective action. </instruction>
                        </instructions>"""             
                       )

# %% [markdown]
# # Supervisor Tools

# %%
from langgraph.graph import MessagesState
from langchain_core.messages import HumanMessage, SystemMessage


def create_ground_agent_tool():
    @tool
    def ground_traffic_control_safety_analysis(
        query: Annotated[str, "Query about ground traffic control, taxiing, runway operations, ground speeds, or ground safety violations"]
    ) -> str:
        """Analyzes ground traffic control operations, ground movement safety, taxiing violations, and runway compliance.
        
        Use this tool when the query involves:
        - Ground movement and taxiing
        - Runway operations and positioning
        - Ground speed violations
        - Ground collision risks
        - Ground trajectory analysis
        """
        config = {
            "configurable": {"thread_id": "ground_thread"},
            "callbacks": [langfuse_handler]
        }
        messages = [HumanMessage(content=query)]
        result = g_agent.invoke({"messages": messages}, config)
        return result['messages'][-1].content
    return ground_traffic_control_safety_analysis


def create_air_agent_tool():
    @tool
    def air_traffic_control_safety_analysis(
        query: Annotated[str, "Query about air traffic control, flight operations, altitude, airborne speeds, or air safety violations"]
    ) -> str:
        """Analyzes air traffic control operations, flight safety, altitude violations, and airborne compliance.
        
        Use this tool when the query involves:
        - Airborne operations and flight phases
        - Altitude and vertical separation
        - Air speed violations
        - 3D collision risks
        - Flight trajectory analysis
        """
        config = {
            "configurable": {"thread_id": "air_thread"},
            "callbacks": [langfuse_handler]
        }
        messages = [HumanMessage(content=query)]
        result = a_agent.invoke({"messages": messages}, config)
        return result['messages'][-1].content
    return air_traffic_control_safety_analysis


def create_pattern_agent_tool():
    @tool
    def traffic_pattern_analysis(
        query: Annotated[str, "Query about traffic patterns, landing/takeoff procedures, pattern compliance, or sequencing conflicts"]
    ) -> str:
        """Analyzes traffic pattern compliance, landing/takeoff procedures, and sequencing conflicts.
        
        Use this tool when the query involves:
        - Traffic pattern compliance
        - Landing approach patterns
        - Takeoff departure patterns
        - Sequencing conflicts between landing and takeoff
        - Pattern violations
        """
        config = {
            "configurable": {"thread_id": "pattern_thread"},
            "callbacks": [langfuse_handler]
        }
        messages = [HumanMessage(content=query)]
        result = p_agent.invoke({"messages": messages}, config)
        return result['messages'][-1].content
    return traffic_pattern_analysis

# %%
# Create the supervisor's agent tools
supervisor_tools = [
    create_ground_agent_tool(),
    create_air_agent_tool(),
    create_pattern_agent_tool()
]

# %%
s_agent = create_agent(llm, 
                       supervisor_tools,
                       checkpointer= mem,
                       system_prompt="""
                        <persona>
                            <role> Airport Safety Supervisor </role>
                            <specialization> Airport Operations and Safety Compliance </specialization>
                        </persona>
                        <task>
                            <description>
                            You are an expert Airport Safety Supervisor responsible for ensuring all aircraft operations comply with established air traffic control regulations and traffic pattern procedures. You utilize specialized agent as tools to analyze aircraft behavior, detect violations, and ensure safe and efficient airport operations. You can assign tasks to the appropriate agents and based on their evaluations, compile comprehensive safety reports and recommendations.
                            </description>
                            <word_limit> 300 words </word_limit>
                        </task>
                        <tools>
                            <agents_as_tools>
                                <agent> Ground Traffic Control Safety Tools </agent>
                                <agent> Air Traffic Control Safety Tools </agent>
                                <agent> Traffic Pattern Analysis Tools </agent>
                            </agents_as_tools>
                        </tools>

                        <instructions>
                            <instruction> Analyze the user's query carefully and determine which agent to assign the task to </instruction>
                            <instruction> User may not give exact function names or may ask in natural language. Carefully analyze the query to determine which tool(s) to invoke based on the information provided and the question asked. </instruction>
                            <instruction> After receiving the agent's response, check if there's any kind of conflicts and whether negotiation is required or not. Find the root cause of the conflict and ask the appropriate agents having conflicts to re-evaluate their findings and provide a revised response. </instruction>
                            <instruction> If negotiation fails more than 3 times, evaluate the situation yourself and provide a final safety assessment. </instruction>
                            <instruction> Compile a final safety report summarizing all findings, violations detected, and recommendations for corrective actions. </instruction>
                            <instruction> Ensure all responses are clear, concise, and actionable. </instruction>
                        </instructions>    
                       """
                       
                       )

# %% [markdown]
# ___________
# 

# %%
# Initialize all tools once at startup
initialize_ground_tools('groundRulebook.json')
initialize_air_tools('airRulebook.json')

# # %%
# config = {
#     "configurable": {"thread_id": "1"},
#     "callbacks": [langfuse_handler]
# }

# messages = [HumanMessage(content="if an aircraft is climbing at 1200 units per minute during landing phase, is it a violation?")]
# messages = s_agent.invoke({"messages": messages}, config)
# for m in messages['messages']:
#     m.pretty_print()

# %%



