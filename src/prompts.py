"""LM prompts, copied from the paper's Appendix 7.1 (pages 15-21).

Only the {placeholders} are filled in by flex.py. Changes from the paper are
marked "ADAPTED" and listed in DEVIATIONS.md.
"""

# ------------------------------------------------------------- system prompt
SYSTEM_2D = """An agent is in a 2D gridworld environment of size 9x9. (0,0) is the top left corner and (8, 8) is the bottom right corner (note this is not a typical coordinate grid).
The environment config has the following attributes:
    X (int): width of the environment
    Y (int): height of the environment
    starts (List[Tuple[int]]): starting coordinate of the agent
    goals pos (List[Tuple[int]]): coordinate position of the goal
    goals color (str): color of the goal
    goals type (str): object type of the goal
    objects{1-3} pos (List[Tuple[int]]): position(s) of other objects in the environment. This will be empty if there is no object in that slot.
    objects{1-3} color (str): color of the corresponding object at the position objects{1-3}. This will be empty if there is no object in that slot.
    objects{1-3} type (str): object type of the corresponding object at the position objects{1-3}. This will be empty if there is no object in that slot."""

# ------------------------------------------------------------------- ADD
ADD_GENERATE_FEATURE = """This is an environment config: {env}

The following is an instruction for a task that the agent needs to complete in this environment. instruction = {instruction}

The following is a history of corrections that the agent has been provided. history = {history}

The following is the most recent addendum to the original instruction after the agent asked for more clarification about the task. addendum = {correction}

This is the current list of features that we already know: {features}.

The feature list contains computable numeric values (e.g. "distance from agent to object X") derived from scene state. These features will be used by a downstream model that has NO access to the instruction, corrections, or addendum text -- only to the feature values.

Consider adding a new feature to this list to explain all parts of the instruction and addendum. Carefully consider all parts of the addendum, especially if multiple objects are mentioned.

1. If adding a new feature would not provide any new information that helps explain the instruction or addendum -- for example, if the existing features already capture all relevant objects, properties, or relationships -- do not propose any additional feature and return "NO NEW FEATURE". Do NOT propose a feature merely because an object exists in the environment or because it could be generally relevant in other contexts -- only if the instruction or addendum clearly implies that object or property matters for the task. If the existing features already cover all relevant entities or relationships mentioned or implied by the instruction and addendum, respond exactly with: NO NEW FEATURE

Add at most one sentence of explanation with specific references to the addendum

2. Only propose a new feature if it clearly adds missing information needed to explain the instruction or addendum. You may provide the name of the specific feature in this environment that explains the instruction and addendum. If there are multiple of the same type of object, please give the average distance to all objects of that type.

Do not mix multiple types or objects in the feature. Please specify a feature (only one feature e.g. if there are multiple possible explanations choose only one most likely object) that we can write code to compute from the position of the agent to other objects in the scene. Please give a different feature in your answer (e.g. if distance to goal feature is already in the list, do not give distance to goal again). Ground your answer in visible objects in the scene, and give an answer (only 1 specific answer (e.g. distance to heavy objects)) that we can compute relative to the position of the agent.

Follow your answer with one newline and at most one sentence of explanation with specific references to the addendum."""

# ------------------------------------------------------------- GENERALIZE
GEN_EXTRACT_INTENT = """This is an environment config: {env}

The following is an instruction for a task that the agent needs to complete in this environment. instruction = {instruction}

The following is a history of corrections that the agent has been provided. history = {history}

The following is the most recent addendum to the original instruction after the agent asked for clarification about the task. addendum = {correction}

Extract the intent behind the human's addendum in at most 2 sentences, explaining the purpose or reasoning behind the addendum. Focus on what the agent needs to achieve and why the human may have said this particular addendum, including any important context or conditions that affect the task. Do not base the explanation on specific locations, as this may change in later scenarios."""

GEN_FEATURE_NAMES = """A robot is in a 2D gridworld environment with the following objects: {env}

The following is an instruction for a task that the agent needs to complete in this environment. instruction = {instruction}

The following is a history of corrections that the agent has been provided. history = {history}

The following is an addendum to the original instruction after the agent asked for clarification about the task. addendum = {correction}

{intent}

The robot has the following set of features: {features}

For each feature, please determine whether the intent is semantically relevant for that feature.

If yes (and only if yes), generalize the feature name using properties of objects in the environment that directly reflect the semantic intent of the instruction or addendum, without creating spurious correlations.

Do not generalize based on properties that are not directly connected to the instruction intent. Do not generalize to multiple properties. Feature names may remain unchanged if they already sufficiently capture the semantic intent. Feature names may remain unchanged if they are already sufficiently general. Do not simply rename a feature that points to the same property. Features that share the same semantic relevance should be generalized to the same name. Only generalize using object properties explicitly listed in the environment.

Return a newline-delimited list of the original feature names, followed by "->", followed by either NO CHANGE or a generalized feature name. For example
feature a -> feature letter
feature b -> feature letter
feature letter -> feature letter
feature 1 -> NO CHANGE"""

# ------------------------------------------------------------------- MASK
MASK_ELEMENT = """This is an environment config: {env}

The following is an instruction for a task that the agent needs to complete in this environment. instruction = {instruction}

The following is a history of corrections that the agent has been provided. history = {history}

The following is an addendum to the original instruction after the agent asked for clarification about the task. addendum = {correction}

The current available features are: {features}

We are evaluating whether {feature}
is part of the minimal set of features needed for the agent to compute its reward given that it has NO access to the instruction, corrections, or addendum text -- only to the feature values. Please return either a 1 or 0 for the following feature: feature = {feature}, where 1 means that the agent uses this feature to calculate its reward and 0 means that the agent does not need this feature when calculating its reward.

Please reason step by step. In particular, consider whether the feature provides precise and relevant information for the task. Also consider whether the feature might lead the agent to treat multiple objects the same way, even if only one of them is relevant to the instruction.

For example, for the instruction go to a book and the features ["book dist", "table dist", "chair dist"], the minimal set would include only the features that refer specifically to the object mentioned in the instruction.

Provide your answer as ONLY a single integer. Do not include any surrounding explanation or text."""

# ---------------------------------------------------------- code generation
# ADAPTED: the paper's generic template shows the Franka signature
# (environment, trajs, robot_env); for 2D we use the 2D inputs and example
# from the same appendix (pages 19-21). The feature name is passed explicitly
# because our LLM calls are single-turn (the paper says "the feature identified above").
EXAMPLE_DISTANCE_2D = '''For example, for "agent distance to book objects" feature, you may write code

```python
from flexible_features.utils.env_utils import get_objects_with_property

def agent_distance_to_book_objects(environment, trajectory, r=3.0):
    # environment is the ground truth environment

    # returns the position(s) of the object(s) with property "book"
    book_objects_pos = get_objects_with_property("book", environment)

    # initialize the feature value
    book_objects_feat = np.zeros(1)

    # iterate through the trajectory
    for i in range(0, len(trajectory) - 1, 2):

        # iterate through the book objects
        for book_object in book_objects_pos:

            # calculate the dist between the agent and the book object (x)
            dx = abs(trajectory[i] - book_object[0])

            # calc the distance between the agent and the book object (y)
            dy = abs(trajectory[i + 1] - book_object[1])
            dist = np.linalg.norm([abs(dx), abs(dy)])

            # Cap distance at r (saturate)
            bump_dist = min(dist, r)
            book_objects_feat += bump_dist

    # return the average distance to the book object(s) for each trajectory
    feature_value = book_objects_feat / len(book_objects_pos)
    return feature_value  # array with dtype=np.float64
```'''

GENERATE_CODE_2D = """This is an environment config: {env}

The feature identified above is: {feature_name}

Based on the feature identified above, write a Python method that takes as input:
* the ground truth environment features specified in the config (dict)
* a trajectory (List[float]) representing the agent's position over time as a list of x,y coordinates (e.g. [0.0 0.0 0.0 1.0] means the agent started at (0,0) and moved to (0,1). The trajectory should be of length 34 (representing 17 timesteps where each timestep has a x,y coordinate for the agent's position)

and outputs:
* the cumulative value for the feature over the course of the entire trajectory (averaged over multiple objects if present) (array with dtype=np.float64).

In your method, you may use get_objects_with_property(property: str, environment: dict), which takes a property name and the environment dict, and returns a list of [x, y] positions for all objects in the environment that have that property, type, or name. You must import this function from flexible_features.utils.env_utils.

{example}

Only include one feature (e.g. distance to book) and not a general feature (e.g. distance to object) in your answer. Do not use objects or properties that do not exist in this environment. Please write code that is generalizable to new environments (for example, the new environment may have objects in different positions than the current environment)

Output your answer in form:
Feature name: "feature name"
Feature code:
```python
import ...
def feature_name(environment, trajectory):
    ...
    return feature_value
```

Please write code for all the features you have identified, and ensure the code is executable. Make sure your code is generalizable to new environments. Don't assume you are given any other information about the environment other than what is explicitly specified in the environment config. Do not include any surrounding explanation or text."""

# ------------------------------------------------- Franka 7DoF (Appendix, arXiv 2610.28893)
# Verbatim from the Franka appendix text. The PDF renders underscores as spaces; they are restored
# in code identifiers and in flexible_features.utils.env_utils. ADAPTED values only:
#   end-effector xy indices 88:90 -> 112:114 (our state layout, DEVIATIONS 23)
#   distance margin 0.4 -> 0.15 (= franka_env.MARGIN, DEVIATIONS 24)
SYSTEM_FRANKA = """A 7DoF Franka robot arm is carrying a full coffee cup / a lit candle / a heavy bowling ball on a tabletop environment. The arm is controlled via a PyBullet simulator.
The environment config has the following attributes:
    objects:
        object1:
            urdf: object1.urdf
            position: [x, y, z]
            properties: [object properties]
        ...
        tabletop: z # z coordinate plane of the tabletop"""

EXAMPLE_ENV_FRANKA = """env:
objects:
    laptop:
        urdf: laptop.urdf
        position: [-0.6, -0.5, 0.64]
        properties: ["laptop", "rectangular", "metal", "electronic"]
    bowl:
        urdf: bowl.urdf
        position: [-0.6, -0.8, 0.9]
        properties: ["bowl", "wooden", "lightweight", "round", "dishware"]
    phone:
        urdf: phone.urdf
        position: [-0.6, -0.5, 0.64]
        properties: ["phone", "lightweight", "metal", "electronic"]"""

# ADAPTED: indices 88:90 -> 112:114
FUNCTION_INPUTS_FRANKA = """* the ground truth environment features specified in the config (dict)
* a batch of trajectories (dim KxTxN)
* the robot environment object (robot_env)
and outputs:
* the cumulative value for the feature over the course of all of the trajectories, shape (K, 1)
Each trajectory batch is a KxTxN tensor where:
K is the number of trajectories in the batch
T is the number of timesteps (21)
N is the state dimension
Each state in the timestep is an N-dimensional vector laid out as follows:
waypt[:7] -- joint angles
orientations.flatten() -- robot link orientations
coords.flatten() -- robot link xyz coordinates
The end-effector xy position is at indices 112:114 of each state vector."""

# ADAPTED: margin=0.4 -> margin=0.15; indices 88:90 -> 112:114
EXAMPLE_DISTANCE_FRANKA = """For example, for "distance to book" feature, you may write code:
'''import numpy as np
from flexible_features.utils.env_utils import get_objects_with_property

def distance_to_book(environment, trajs, robot_env, margin=0.15):
    \"\"\"
    Computes cumulative dist reward from end-effector to book in xy coords.
    Params:
        environment -- dict with 'objects' mapping object names to their data
        trajs -- np.ndarray of shape (K, T, N), batch of K trajectories
        robot_env -- robot environment object for live object position lookup
    \"\"\"
    book_positions = get_objects_with_property("book", environment, robot_env)
    feat_val = np.zeros((trajs.shape[0], 1))
    for pos in book_positions:
        book_xy = np.asarray(pos[:2])
        ee_xy = trajs[:, :, 112:114]
        dists = np.linalg.norm(ee_xy - book_xy, axis=2) - margin
        feat_val += np.sum(-((dists < 0) * dists), axis=1, keepdims=True)
    return feat_val / max(1, len(book_positions)) '''
feat_val is a (K, 1) array representing the average over matched objects of the summed per-timestep distance reward across the trajectory batch."""

# ADAPTED: link6_rot[:, :, 2, 0] (EE x-axis) -> [:, :, 2, 1] (link-6 y-axis), the entry that equals
# cos(cup tilt) on our FR3; comment and variable name changed to match (DEVIATIONS 26).
EXAMPLE_ORIENTATION_FRANKA = """Another example, for "orientation of coffee" feature, you may write code:
'''import numpy as np

def coffee_orientation_feature(environment, trajs, robot_env):
    \"\"\"Computes the coffee orientation feature by checking if the end effector is oriented vertically.\"\"\"
    # Rotation matrix of link6 is stored as a flattened 3x3 at indices 61:70
    link6_rot_flat = trajs[:, :, 61:70]
    K, T, _ = link6_rot_flat.shape
    link6_rot = link6_rot_flat.reshape(K, T, 3, 3)
    # The z-component of the link-6 y-axis indicates how much it points upward
    # Pulled directly from rotation matrix (no additional transform needed)
    ee_y_axis_z_component = link6_rot[:, :, 2, 1]
    return np.sum(1 - ee_y_axis_z_component, axis=1, keepdims=True)
'''"""

# Shared template, Franka slots filled. ADAPTED (as GENERATE_CODE_2D): env and feature name
# passed explicitly, because our LLM calls are single-turn.
GENERATE_CODE_FRANKA = """This is an environment config: {env}

The feature identified above is: {feature_name}

Based on the feature identified above, write a Python method that takes as input:
""" + FUNCTION_INPUTS_FRANKA + """
In your method, you may use get_objects_with_property(property: str, environment: dict, robot_env), which takes a property name, the environment dict, and the robot environment object, and returns a list of [x, y, z] positions for all objects in the environment that have that property, type, or name. You must import this function from flexible_features.utils.env_utils.
""" + EXAMPLE_DISTANCE_FRANKA + """
""" + EXAMPLE_ORIENTATION_FRANKA + """
Only include one feature (e.g. distance to book) and not a general feature (e.g. distance to object) in your answer. Do not use objects or properties that do not exist in this environment. Please write code that is generalizable to new environments (for example, the new environment may have objects in different positions than the current environment)
Output your answer in form:
Feature name: "feature name"
Feature code:
```python
import ...
def feature_name(environment, trajs, robot_env):
    feat_val = np.zeros((trajs.shape[0], 1))
    for pos in ...:
        ...
        feat_val += ...
    # (K, 1)
    return feat_val
```
Please write code for all the features you have identified, and ensure the code is executable. Make sure your code is generalizable to new environments. Don't assume you are given any other information about the environment other than what is explicitly specified in the environment config. Do not include any surrounding explanation or text."""

CODE_RETRY = """

Your previous code failed with this error:
{error}
Please fix it and answer again in the same format."""

# ------------------------------------------------------------- baselines
# Appendix 7.2. MFE and USF use the same code-generation and masking prompts as FLEX.
MFE_EXHAUSTIVE = """This is an environment config: {env}

Use this to give specific feature(s) in that environment that explains what are relevant properties in the environment. If there are multiple of the same object, please give the average distance to all objects of that type.

Please specify feature(s) that we can write code to compute from the position of the agent to other objects in the scene. This is the current list of features that we already know: {features}. Please give different features in your answer (e.g. if distance to goal feature is already in the list, do not give distance to goal again).

Please give your confidence for each feature between 0 and 1. You may ground your answer in visible objects in the scene, and give answers that we can compute relative to the position of the agent."""

USF_UPDATE = """This is an environment config: {env}

The following is an instruction for a task that the agent needs to complete in this environment. instruction = {instruction}

The following is a history of corrections that the agent has been provided. history = {history}

The following is the most recent addendum to the original instruction after the agent asked for clarification about the task. addendum = {correction}

Based on this, create a feature list that contains computable numeric values (e.g. "distance from agent to object X") derived from scene state. These features will be used by a downstream model that has NO access to the instruction, corrections, or addendum text -- only to the feature values.

If there are multiple of the same object, please give the average distance to all objects of that type. Please specify feature(s) that we can write code to compute from the position of the agent to other objects in the scene. Every feature in your answer must be unique (e.g. if one feature is distance to goal, do not create another feature that is distance to goal again).Please give your confidence for each feature between 0 and 1. Ground your answer in visible objects in the scene, and give answers that we can compute relative to the position of the agent."""

# ADAPTED: GEN_FEATURE_NAMES opens with "A robot is in a 2D gridworld environment"; the appendix gives
# no Franka version, so for the FR3 that phrase reads "a tabletop environment" (wording of
# SYSTEM_FRANKA). Everything else is GEN_FEATURE_NAMES verbatim (DEVIATIONS 27).
GEN_FEATURE_NAMES_FRANKA = GEN_FEATURE_NAMES.replace("A robot is in a 2D gridworld environment",
                                                     "A robot is in a tabletop environment", 1)
assert GEN_FEATURE_NAMES_FRANKA != GEN_FEATURE_NAMES
