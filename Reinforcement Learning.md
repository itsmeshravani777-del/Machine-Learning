

# Reinforcement Learning

## 1. Introduction to Reinforcement Learning

### 1.1 What is Reinforcement Learning?

Reinforcement Learning (RL) is a type of Machine Learning in which an intelligent system, called an **agent**, learns how to make decisions by interacting with an environment.

The agent performs actions in the environment and receives feedback in the form of rewards or penalties. Based on this feedback, it gradually learns which actions produce better results.

Unlike supervised learning, reinforcement learning does not require a dataset containing correct answers for every input. Instead, the agent learns through trial and error.

**Example:**

Consider a robot learning to navigate through a room.

1. The robot observes its current position.
2. It chooses an action, such as moving forward, backward, left, or right.
3. The environment responds to the action.
4. The robot receives a reward if it moves closer to its destination or a penalty if it hits an obstacle.
5. The robot learns from these experiences and improves its future decisions.

After repeated interactions, the robot develops a strategy to reach its destination efficiently.

### 1.2 Basic Working of Reinforcement Learning

The reinforcement learning process follows a continuous interaction between the agent and the environment.

**Working process:**

1. The agent observes the current state of the environment.
2. The agent selects an action according to its current policy.
3. The environment executes the action.
4. The environment moves to a new state.
5. The agent receives a reward or penalty.
6. The agent updates its knowledge based on the experience.
7. The process continues until the task is completed or a termination condition is reached.

**Basic interaction cycle:**

```text
        +------------------+
        |      Agent       |
        +------------------+
                 |
          Selects Action
                 |
                 v
        +------------------+
        |   Environment    |
        +------------------+
                 |
          New State + Reward
                 |
                 v
        +------------------+
        |      Agent       |
        +------------------+
                 |
          Learns and Improves
                 |
                 v
          Next Interaction
```

### 1.3 Real-Life Examples

| Application | Agent | Environment | Reward |
|---|---|---|---|
| Game playing | Game AI | Game board | Winning the game |
| Self-driving car | Autonomous vehicle | Road and traffic | Safe driving |
| Robot navigation | Robot | Physical surroundings | Reaching the destination |
| Traffic signal control | Traffic controller | Road network | Reduced traffic congestion |
| Recommendation system | Recommendation algorithm | User interaction | Positive user engagement |
| Resource management | Management agent | Computing system | Efficient resource utilization |

### 1.4 Characteristics of Reinforcement Learning

1. **Learning through interaction:** The agent learns by interacting with the environment.
2. **Trial and error:** The agent discovers effective actions through experimentation.
3. **Reward-based learning:** Rewards and penalties guide the learning process.
4. **Sequential decision-making:** Actions can influence future states and rewards.
5. **Delayed feedback:** The benefit or cost of an action may become clear only after several steps.
6. **Continuous improvement:** The agent improves its policy through experience.
7. **Exploration and exploitation:** The agent must balance trying new actions with using actions already known to be effective.

---

## 2. Need for Reinforcement Learning

Traditional machine learning methods are not suitable for every problem. Some problems involve continuous decision-making, changing environments, and situations where the correct action is not known in advance.

Reinforcement Learning is needed when a system must learn the best decisions through interaction and feedback.

### 2.1 Reasons for Using Reinforcement Learning

**1. Learning Without Labeled Data**

In supervised learning, every training example requires a corresponding correct output. In reinforcement learning, the agent learns from rewards instead of requiring labeled answers for every situation.

**2. Solving Sequential Decision Problems**

Many real-world problems require a sequence of actions rather than a single prediction.

For example, a robot must make several movement decisions before reaching its destination.

**3. Handling Dynamic Environments**

Reinforcement learning can be useful when the environment changes over time. The agent can improve its decisions using newly collected experiences.

**4. Learning Through Experience**

The agent can discover strategies that were not explicitly programmed by a developer.

**5. Optimizing Long-Term Rewards**

An action that gives an immediate reward may not always be the best choice in the long term. Reinforcement learning considers future rewards while selecting actions.

**6. Automating Decision-Making**

It can be used to automate complex tasks such as robot movement, traffic management, and resource allocation.

**7. Adapting to Different Situations**

An agent can learn different actions for different states instead of following a fixed sequence of instructions.

### 2.2 Example

Consider an AI agent learning to play chess.

- It does not receive the correct move for every possible board position.
- It selects moves and observes the consequences.
- It receives a positive reward for winning and a negative reward for losing.
- It learns to select moves that increase its probability of winning.

Thus, reinforcement learning helps the agent learn a strategy through repeated experience.

---

## 3. Components of Reinforcement Learning

A reinforcement learning system consists of several important components that work together.

### 3.1 Agent

The agent is the learner or decision-maker that interacts with the environment.

It observes the current situation, selects actions, receives rewards, and improves its decision-making strategy.

**Example:** A robot learning to move through a room.

### 3.2 Environment

The environment is the external system or world with which the agent interacts.

It receives actions from the agent and provides the next state and corresponding reward.

**Example:** The room, obstacles, and destination in a robot navigation problem.

### 3.3 State

A state represents the current situation of the environment at a particular time.

It provides information that helps the agent decide which action to take.

**Example:** The current position of a robot and the locations of nearby obstacles.

### 3.4 Action

An action is a decision or movement performed by the agent.

The available actions depend on the problem.

**Examples:**
- Moving left or right.
- Accelerating or braking.
- Selecting a chess move.
- Increasing or decreasing a temperature setting.

### 3.5 Reward

A reward is numerical feedback received by the agent after performing an action.

It indicates whether the result of an action is desirable.

- Positive reward: Indicates a beneficial outcome.
- Negative reward: Indicates an undesirable outcome.
- Zero reward: Indicates no immediate reward or penalty.

**Example:**

A robot receives:

- +10 for reaching its destination.
- -5 for hitting an obstacle.
- -1 for every unnecessary movement.

### 3.6 Policy

A policy defines the strategy used by the agent to select actions in different states.

It determines what action the agent should take when it observes a particular state.

A policy is generally represented by:

\[
\pi(a \mid s)
\]

Where:

- \(\pi\) = Policy.
- \(a\) = Action.
- \(s\) = Current state.

### 3.7 Value Function

A value function estimates how beneficial a state or action is in terms of expected future rewards.

It helps the agent evaluate long-term outcomes rather than considering only immediate rewards.

There are two important value functions:

1. State Value Function.
2. Action Value Function.

### 3.8 Model of the Environment

A model represents how the environment behaves.

It predicts the next state and reward for a particular state-action combination.

A model may estimate:

- The probability of reaching the next state.
- The reward received after an action.

Not all reinforcement learning algorithms require an environment model.

### 3.9 Summary of Components

| Component | Meaning |
|---|---|
| Agent | Learner or decision-maker |
| Environment | World in which the agent operates |
| State | Current situation |
| Action | Decision performed by the agent |
| Reward | Feedback received after an action |
| Policy | Strategy for selecting actions |
| Value Function | Estimate of expected future rewards |
| Model | Prediction of environment behavior |

---

## 4. Comparison of Supervised, Unsupervised and Reinforcement Learning

Machine Learning can be broadly divided into supervised learning, unsupervised learning, and reinforcement learning.

### 4.1 Supervised Learning

Supervised learning is a type of machine learning in which a model is trained using labeled data.

Each training example contains an input and its corresponding correct output.

**Example:** Training a model to identify whether an email is spam or not spam.

### 4.2 Unsupervised Learning

Unsupervised learning is a type of machine learning in which a model works with unlabeled data and discovers hidden patterns, structures, or groups.

**Example:** Grouping customers according to their purchasing behavior using clustering.

### 4.3 Reinforcement Learning

Reinforcement learning is a type of machine learning in which an agent learns through interaction with an environment and improves its decisions using rewards and penalties.

**Example:** Training an AI agent to play a video game.

### 4.4 Detailed Comparison

| Parameter | Supervised Learning | Unsupervised Learning | Reinforcement Learning |
|---|---|---|---|
| Training Data | Labeled data | Unlabeled data | Interaction experience |
| Learning Method | Learning from correct outputs | Finding hidden patterns | Learning through rewards |
| Main Objective | Predict outputs | Discover data structure | Maximize cumulative reward |
| Feedback | Direct correct answer | No direct feedback | Reward or penalty |
| Decision Making | Usually predicts an output | Finds patterns or groups | Selects actions |
| Learning Process | Input-output mapping | Pattern discovery | Trial and error |
| Human Supervision | Required during training | Not required for labels | Reward mechanism is defined |
| Examples | Classification, regression | Clustering, dimensionality reduction | Game playing, robotics |

### 4.5 Key Differences

- Supervised learning learns from labeled examples.
- Unsupervised learning discovers patterns from unlabeled data.
- Reinforcement learning learns which actions are beneficial through interaction and rewards.

---

## 5. Applications of Reinforcement Learning

Reinforcement learning is used in applications where a system needs to make decisions and improve its performance through experience.

### 5.1 Game Playing

Reinforcement learning is used to train AI agents to play games such as chess, Go, and video games.

The agent learns effective strategies by receiving rewards for winning and penalties for losing.

### 5.2 Robotics

Robots can learn how to walk, pick up objects, avoid obstacles, and perform complex movements.

The robot improves its actions by interacting with the physical environment.

### 5.3 Autonomous Vehicles

Self-driving vehicles can use reinforcement learning techniques to improve decision-making in areas such as:

- Lane selection.
- Acceleration and braking.
- Route planning.
- Traffic navigation.

Safety validation is essential before applying such systems to real roads.

### 5.4 Healthcare

Reinforcement learning can support research into treatment planning, resource allocation, and personalized decision-support systems.

Any real clinical application requires appropriate medical validation and human oversight.

### 5.5 Finance

It can be applied to portfolio management, automated trading research, and financial resource allocation.

### 5.6 Traffic Management

Reinforcement learning can optimize traffic signals by observing traffic conditions and adjusting signal timings to reduce congestion.

### 5.7 Recommendation Systems

It can help recommendation systems improve suggestions by learning from user interactions, such as clicks, ratings, and engagement.

### 5.8 Industrial Automation

It can optimize production processes, energy consumption, machine operations, and resource allocation.

### 5.9 Cloud Computing

Reinforcement learning can help allocate computing resources dynamically according to changing workload requirements.

---

## 6. Challenges of Reinforcement Learning

Although reinforcement learning is powerful, it has several challenges.

### 6.1 Exploration vs Exploitation

The agent must balance trying new actions and selecting actions that are already known to produce good results.

Too much exploration can waste time, while too much exploitation can prevent the discovery of better strategies.

### 6.2 Large State and Action Spaces

Some environments contain a huge number of possible states and actions.

For example, chess has an extremely large number of possible board configurations.

Learning in such environments requires more computational resources.

### 6.3 Reward Design

Designing an appropriate reward function is difficult.

If rewards are poorly designed, the agent may learn unexpected or undesirable behavior.

### 6.4 Delayed Rewards

The agent may perform an action whose positive or negative consequences appear much later.

It can therefore be difficult to identify which earlier actions contributed to the final result.

### 6.5 High Training Time

Reinforcement learning may require many interactions with the environment before the agent learns an effective policy.

### 6.6 Sample Inefficiency

Some algorithms require a large number of experiences to learn useful behavior.

This can be expensive when interactions involve real-world equipment.

### 6.7 Stability and Convergence

Some reinforcement learning algorithms may be unstable or fail to converge under certain conditions.

### 6.8 Safety Issues

An agent may perform risky actions while exploring.

In real-world applications, safety constraints and controlled training environments are important.

### 6.9 Generalization

An agent trained in one environment may not perform well in a different environment.

### 6.10 Summary

| Challenge | Explanation |
|---|---|
| Exploration vs Exploitation | Balancing new actions and known good actions |
| Large State Space | Too many possible situations |
| Reward Design | Difficulty in defining suitable rewards |
| Delayed Rewards | Rewards may arrive after many actions |
| Training Time | Requires many interactions |
| Sample Inefficiency | May need large amounts of experience |
| Stability | Learning may become unstable |
| Safety | Exploration may cause harmful actions |
| Generalization | May perform poorly in unfamiliar environments |

---

# 7. Markov Decision Process (MDP)

## 7.1 Introduction to Markov Decision Process

A Markov Decision Process (MDP) is a mathematical framework used to represent sequential decision-making problems under uncertainty.

It describes how an agent interacts with an environment, takes actions, changes states, and receives rewards.

MDP provides the foundation for many reinforcement learning algorithms.

**Example:**

Consider a robot navigating through a grid.

- The robot's current position represents the state.
- Moving up, down, left, or right represents an action.
- The robot's new position represents the next state.
- Reaching the destination provides a positive reward.
- Hitting an obstacle provides a negative reward.

This problem can be represented using an MDP.

## 7.2 Mathematical Representation of MDP

An MDP is generally represented by the following tuple:

\[
MDP = (S, A, P, R, \gamma)
\]

Where:

- \(S\) = Set of all possible states.
- \(A\) = Set of all possible actions.
- \(P\) = State transition probability.
- \(R\) = Reward function.
- \(\gamma\) = Discount factor.

### 1. State Space (S)

The state space represents all possible states that the environment can occupy.

**Example:** All possible positions of a robot in a grid.

### 2. Action Space (A)

The action space represents all possible actions available to the agent.

**Example:** Up, down, left, and right.

### 3. Transition Probability (P)

Transition probability describes the probability of reaching a particular next state after taking an action in the current state.

It is represented as:

\[
P(s' \mid s,a)
\]

Where:

- \(s\) = Current state.
- \(a\) = Selected action.
- \(s'\) = Next state.

**Example:**

A robot attempts to move right.

- Probability of moving right successfully = 0.8.
- Probability of remaining in the same position = 0.2.

The transition probabilities describe the uncertainty in the environment.

### 4. Reward Function (R)

The reward function defines the immediate reward received after taking an action and reaching a particular next state.

It can be represented as:

\[
R(s,a,s')
\]

**Example:**

- Reaching the destination: +10.
- Hitting an obstacle: -5.
- Normal movement: -1.

### 5. Discount Factor (γ)

The discount factor determines the importance of future rewards compared with immediate rewards.

Its value generally lies between 0 and 1.

\[
0 \leq \gamma \leq 1
\]

- If \(\gamma = 0\), the agent considers only immediate rewards.
- If \(\gamma\) is close to 1, future rewards receive greater importance.
- A higher discount factor encourages consideration of long-term outcomes.

## 7.3 Markov Property

The Markov Property states that the future state depends only on the current state and current action, rather than the complete history of previous states and actions.

In simple words, if the current state is known, the complete past history is not required to predict the next state.

**Mathematical Representation:**

\[
P(S_{t+1} \mid S_t,A_t,S_{t-1},\ldots,S_0)
=
P(S_{t+1} \mid S_t,A_t)
\]

Where:

- \(S_t\) = Current state.
- \(A_t\) = Current action.
- \(S_{t+1}\) = Next state.

**Example:**

Suppose a robot is currently located at position (2, 3).

If the current position contains all the information required to determine its next movement, the agent does not need the complete sequence of positions visited earlier.

This satisfies the Markov Property.

### Importance of Markov Property

1. Simplifies the representation of sequential problems.
2. Reduces the need to store complete interaction history.
3. Makes mathematical analysis easier.
4. Provides the foundation for MDP-based algorithms.
5. Helps calculate value functions and optimal policies.

## 7.4 Episodic and Continuing Tasks

Reinforcement learning tasks can be classified into episodic tasks and continuing tasks.

### A. Episodic Tasks

An episodic task is a task that has a clearly defined beginning and ending.

The interaction between the agent and the environment continues until a terminal condition is reached.

Each complete interaction is called an episode.

**Examples:**

- Playing a game.
- Solving a maze.
- Completing a robot navigation task.
- Winning or losing a chess match.

**Characteristics:**

1. Has a starting state.
2. Has a terminal state.
3. The agent completes one episode before starting another.
4. Rewards may be accumulated throughout the episode.
5. The environment may reset after an episode.

### B. Continuing Tasks

A continuing task is a task that does not have a natural terminal state.

The agent continuously interacts with the environment without a fixed ending.

**Examples:**

- Traffic signal management.
- Industrial temperature control.
- Continuous resource allocation.
- Network traffic management.

**Characteristics:**

1. Does not have a natural terminal state.
2. Interaction continues indefinitely.
3. The agent continuously receives rewards.
4. Decisions affect future system behavior.
5. It often uses a discount factor to calculate long-term returns.

### C. Difference Between Episodic and Continuing Tasks

| Parameter | Episodic Tasks | Continuing Tasks |
|---|---|---|
| Ending | Has a terminal state | No natural terminal state |
| Structure | Divided into episodes | Continuous interaction |
| Reset | May reset after each episode | Usually continues without reset |
| Reward | Accumulated during an episode | Accumulated continuously |
| Examples | Chess, maze, video games | Traffic control, temperature control |

## 7.5 Return in Reinforcement Learning

Return is the total accumulated reward received by an agent from a particular time step onward.

It is used to measure the long-term benefit of an agent's actions.

**Mathematical Representation:**

\[
G_t = R_{t+1} + \gamma R_{t+2} + \gamma^2 R_{t+3} + \cdots
\]

General form:

\[
G_t = \sum_{k=0}^{\infty}\gamma^k R_{t+k+1}
\]

Where:

- \(G_t\) = Return at time step \(t\).
- \(R_{t+k+1}\) = Future reward.
- \(\gamma\) = Discount factor.
- \(k\) = Number of steps into the future.

**Example:**

Suppose an agent receives the following rewards:

- First step: 5
- Second step: 10
- Third step: 20

If the discount factor is 0.5:

\[
G_t = 5 + (0.5 \times 10) + (0.5^2 \times 20)
\]

\[
G_t = 5 + 5 + 5
\]

\[
G_t = 15
\]

Thus, the discounted return is 15.

---

# 8. Reinforcement Learning Framework

## 8.1 Introduction

The reinforcement learning framework describes how an agent learns to select actions to maximize the total expected reward.

It uses concepts such as:

1. Policy.
2. State Value Function.
3. Action Value Function.
4. Bellman Equation.
5. Optimal Policy.

These concepts help the agent evaluate different decisions and select better actions.

## 8.2 Policy

A policy is the strategy followed by an agent to decide which action to take in a particular state.

It defines the behavior of the agent.

A policy is represented by:

\[
\pi(a \mid s)
\]

Where:

- \(\pi\) = Policy.
- \(a\) = Action.
- \(s\) = Current state.

There are two major types of policies.

### A. Deterministic Policy

A deterministic policy selects one specific action for every state.

It can be represented as:

\[
a = \pi(s)
\]

**Example:**

If a robot is at position A, the policy always selects the action "move right."

**Characteristics:**

- Selects one fixed action for a given state.
- Does not involve randomness.
- Easy to understand and implement.
- Useful when the best action is already known.

### B. Stochastic Policy

A stochastic policy assigns probabilities to different actions in a given state.

It can be represented as:

\[
\pi(a \mid s) = P(A_t=a \mid S_t=s)
\]

**Example:**

A robot may select:

- Move left: 20%.
- Move right: 50%.
- Move forward: 30%.

The action is selected according to these probabilities.

**Characteristics:**

- Allows multiple possible actions.
- Supports exploration.
- Useful in uncertain environments.
- Can help prevent the agent from following a fixed strategy too early.

### Difference Between Deterministic and Stochastic Policy

| Deterministic Policy | Stochastic Policy |
|---|---|
| Selects one fixed action | Selects actions using probabilities |
| No randomness | Includes randomness |
| Easier to implement | Requires probability distribution |
| Suitable for fixed decisions | Useful for exploration and uncertainty |

## 8.3 State Value Function

The State Value Function estimates how good it is for an agent to be in a particular state while following a particular policy.

It represents the expected future return starting from state \(s\).

It is represented as:

\[
V^\pi(s) = E_\pi[G_t \mid S_t=s]
\]

Where:

- \(V^\pi(s)\) = Value of state \(s\) under policy \(\pi\).
- \(E_\pi\) = Expected value when following policy \(\pi\).
- \(G_t\) = Return from time step \(t\).
- \(S_t\) = Current state.

**Example:**

Consider a robot navigating through a maze.

- State A is close to the destination.
- State B is far from the destination.
- State C contains an obstacle.

State A may have a higher value than State B or State C because it provides a better expected future reward.

**Importance:**

1. Evaluates the long-term usefulness of a state.
2. Helps compare different states.
3. Supports policy evaluation.
4. Helps the agent make better decisions.

## 8.4 Action Value Function

The Action Value Function estimates the expected return obtained by taking a particular action in a particular state and then following a policy.

It is also known as the Q-function.

It is represented as:

\[
Q^\pi(s,a) = E_\pi[G_t \mid S_t=s,A_t=a]
\]

Where:

- \(Q^\pi(s,a)\) = Value of taking action \(a\) in state \(s\).
- \(s\) = Current state.
- \(a\) = Selected action.
- \(G_t\) = Future return.

**Example:**

Suppose a robot is at a particular position and has three possible actions:

| Action | Q-Value |
|---|---:|
| Move left | 5 |
| Move right | 10 |
| Move forward | 7 |

The agent may select "Move right" because it has the highest Q-value.

**Importance:**

1. Evaluates individual actions.
2. Helps select better actions.
3. Supports Q-learning.
4. Helps estimate long-term action quality.

## 8.5 Difference Between State Value and Action Value Function

| State Value Function | Action Value Function |
|---|---|
| Evaluates a state | Evaluates a state-action pair |
| Represented by V(s) | Represented by Q(s, a) |
| Estimates expected return from a state | Estimates expected return after taking a particular action |
| Helps evaluate states | Helps compare actions |
| Used in policy evaluation | Used in Q-learning and action selection |

## 8.6 Relationship Between State Value and Action Value

The state value function can be calculated using the action value function and the policy.

\[
V^\pi(s) = \sum_a \pi(a \mid s)Q^\pi(s,a)
\]

This means the value of a state is the expected value of all possible actions, weighted by their probabilities under the policy.

---

# 9. Bellman Equation

## 9.1 Introduction

The Bellman Equation is a fundamental concept in reinforcement learning and dynamic programming.

It expresses the value of a state or action in terms of:

1. Immediate reward.
2. Expected future value.

In simple words, the value of the current state is equal to the immediate reward plus the discounted value of future states, considering the agent's policy.

The Bellman Equation allows complex decision-making problems to be divided into smaller and simpler calculations.

## 9.2 Bellman Expectation Equation

The Bellman Expectation Equation calculates the value of a state when the agent follows a particular policy.

### A. Bellman Expectation Equation for State Value Function

\[
V^\pi(s) =
\sum_a \pi(a \mid s)
\sum_{s'} P(s' \mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
\]

**Explanation:**

- \(V^\pi(s)\) = Current state value.
- \(\pi(a \mid s)\) = Probability of selecting action \(a\).
- \(P(s' \mid s,a)\) = Probability of reaching next state \(s'\).
- \(R(s,a,s')\) = Immediate reward.
- \(\gamma\) = Discount factor.
- \(V^\pi(s')\) = Value of the next state.

The equation calculates the expected value by considering possible actions and possible next states.

### B. Bellman Expectation Equation for Action Value Function

\[
Q^\pi(s,a) =
\sum_{s'}P(s' \mid s,a)
\left[
R(s,a,s')+
\gamma\sum_{a'}\pi(a' \mid s')Q^\pi(s',a')
\right]
\]

It calculates the expected value of taking an action and then following the policy in future states.

## 9.3 Bellman Optimality Equation

The Bellman Optimality Equation calculates the maximum possible value that an agent can obtain by following an optimal policy.

It assumes that the agent always selects the best available action.

### A. Optimal State Value Function

\[
V^*(s) =
\max_a \sum_{s'}P(s' \mid s,a)
[R(s,a,s')+\gamma V^*(s')]
\]

Where:

- \(V^*(s)\) = Optimal value of state \(s\).
- \(\max_a\) = Selects the action with the highest expected value.
- \(P(s' \mid s,a)\) = Transition probability.
- \(R(s,a,s')\) = Immediate reward.
- \(\gamma\) = Discount factor.

### B. Optimal Action Value Function

\[
Q^*(s,a) =
\sum_{s'}P(s' \mid s,a)
[R(s,a,s')+\gamma\max_{a'}Q^*(s',a')]
\]

It calculates the optimal action value by considering the immediate reward and the maximum possible future action value.

## 9.4 Difference Between Bellman Expectation and Optimality Equations

| Bellman Expectation Equation | Bellman Optimality Equation |
|---|---|
| Evaluates a particular policy | Evaluates the optimal policy |
| Uses policy probabilities | Uses maximum value |
| Considers actions according to the policy | Selects the best action |
| Helps in policy evaluation | Helps in finding optimal behavior |
| Does not necessarily produce the best policy | Aims to produce the best policy |

## 9.5 Numerical Example of Bellman Equation

Suppose an agent is in State A and performs an action.

The following information is given:

- Immediate reward = 5.
- Discount factor = 0.9.
- Value of the next state = 10.

Using the Bellman equation:

\[
V(s) = R + \gamma V(s')
\]

Substituting the values:

\[
V(s) = 5 + (0.9 \times 10)
\]

\[
V(s) = 5 + 9
\]

\[
V(s) = 14
\]

Therefore, the value of the current state is 14.

---

# 10. Optimal Policy

## 10.1 Introduction

An optimal policy is a policy that provides the maximum expected cumulative reward over time.

It represents the best possible strategy for an agent in a given environment.

An optimal policy is represented as:

\[
\pi^*
\]

The objective of reinforcement learning is generally to learn a policy that maximizes expected return.

## 10.2 Characteristics of Optimal Policy

1. Selects actions that maximize expected cumulative reward.
2. Considers both immediate and future rewards.
3. Provides the best possible strategy for the environment.
4. Uses the optimal value function to compare actions.
5. May change its decisions depending on the current state.

## 10.3 Mathematical Representation

The optimal policy selects an action with the highest optimal action value.

\[
\pi^*(s) = \arg\max_a Q^*(s,a)
\]

Where:

- \(\pi^*(s)\) = Optimal action for state \(s\).
- \(\arg\max\) = Returns the action that produces the maximum value.
- \(Q^*(s,a)\) = Optimal action value.

**Example:**

Suppose an agent has three possible actions:

| Action | Q-Value |
|---|---:|
| Action A | 4 |
| Action B | 9 |
| Action C | 6 |

The optimal policy selects Action B because it has the highest Q-value.

## 10.4 Importance of Optimal Policy

- Maximizes expected long-term rewards.
- Improves decision-making.
- Reduces unnecessary actions.
- Helps solve complex sequential problems.
- Provides a foundation for intelligent autonomous systems.

---

# 11. Reinforcement Learning Algorithms

Reinforcement learning algorithms are methods used by an agent to learn an effective policy through interaction with an environment.

Different algorithms use different techniques to estimate values, explore actions, and improve decision-making.

Important algorithms and strategies include:

1. Exploration vs Exploitation.
2. Epsilon-Greedy Strategy.
3. Dynamic Programming.
4. Q-Learning.

---

# 12. Exploration vs Exploitation

## 12.1 Introduction

Exploration and exploitation are two important concepts in reinforcement learning.

An agent must decide whether to try a new action or select an action that it already knows produces a good reward.

This decision is known as the exploration-exploitation trade-off.

## 12.2 Exploration

Exploration means trying new or less frequently selected actions to discover potentially better rewards.

The agent gathers information about the environment and learns the consequences of different actions.

**Example:**

A robot is exploring a room.

It has already discovered that moving right gives a reward of 5. However, it has not tried moving left.

It moves left to determine whether that action provides a better result.

This is exploration.

**Advantages:**

1. Helps discover better actions.
2. Provides new information about the environment.
3. Prevents the agent from following a poor strategy permanently.
4. Improves learning in unfamiliar environments.

**Disadvantages:**

1. May produce low rewards initially.
2. Can waste time on ineffective actions.
3. May involve risky decisions in real-world environments.

## 12.3 Exploitation

Exploitation means selecting the action that is currently known to provide the highest expected reward.

The agent uses its existing knowledge to obtain good results.

**Example:**

The robot has already learned that moving right gives a reward of 10, while moving left gives a reward of 3.

It selects moving right because it currently appears to be the best action.

This is exploitation.

**Advantages:**

1. Uses previously learned knowledge.
2. Helps obtain higher immediate rewards.
3. Avoids repeatedly testing known poor actions.
4. Improves performance when the best actions are already known.

**Disadvantages:**

1. May prevent discovery of better actions.
2. Can lead to a suboptimal strategy.
3. May fail when the environment changes.

## 12.4 Difference Between Exploration and Exploitation

| Exploration | Exploitation |
|---|---|
| Tries new actions | Selects known good actions |
| Focuses on gathering information | Focuses on obtaining rewards |
| May produce lower immediate rewards | Often produces higher immediate rewards |
| Helps discover better strategies | Uses existing knowledge |
| Important during learning | Important during decision-making |

## 12.5 Exploration-Exploitation Trade-Off

A successful reinforcement learning agent must maintain a balance between exploration and exploitation.

- Too much exploration: The agent keeps trying new actions and may fail to use its learned knowledge.
- Too much exploitation: The agent may repeatedly select a familiar action and miss better opportunities.

The correct balance depends on the environment and learning stage.

**Example:**

A recommendation system may explore new products to understand user preferences while continuing to recommend products that the user has previously liked.

---

# 13. Epsilon-Greedy Strategy

## 13.1 Introduction

The Epsilon-Greedy Strategy is a simple and commonly used method for balancing exploration and exploitation in reinforcement learning.

It uses a parameter called epsilon (\(\epsilon\)) to control the probability of exploration.

The agent behaves in two ways:

1. With probability \(\epsilon\), it selects a random action.
2. With probability \(1-\epsilon\), it selects the action with the highest estimated value.

## 13.2 Mathematical Representation

\[
\pi(a \mid s) =
\begin{cases}
\text{Random action}, & \text{with probability } \epsilon \\
\text{Greedy action}, & \text{with probability } 1-\epsilon
\end{cases}
\]

Where:

- \(\epsilon\) = Exploration probability.
- \(1-\epsilon\) = Exploitation probability.

## 13.3 Working of Epsilon-Greedy Strategy

1. The agent observes the current state.
2. It generates a random number between 0 and 1.
3. If the random number is less than epsilon, the agent selects a random action.
4. Otherwise, it selects the action with the highest Q-value.
5. The agent performs the selected action.
6. It receives a reward and updates its knowledge.
7. The process repeats.

## 13.4 Example

Suppose:

\[
\epsilon = 0.2
\]

Then:

\[
P(\text{Exploration}) = 0.2 = 20\%
\]

\[
P(\text{Exploitation}) = 1-0.2 = 0.8 = 80\%
\]

Therefore:

- The agent explores 20% of the time.
- The agent exploits 80% of the time.

## 13.5 Epsilon Decay

During the initial learning stage, the agent should explore more to discover different actions.

As learning progresses, the agent can gradually reduce exploration and use its learned knowledge more frequently.

This process is called epsilon decay.

A common decay formula is:

\[
\epsilon_{\text{new}} =
\max(\epsilon_{\min},\epsilon_{\text{old}}\times d)
\]

Where:

- \(\epsilon_{\text{new}}\) = Updated exploration probability.
- \(\epsilon_{\text{old}}\) = Previous exploration probability.
- \(d\) = Decay factor.
- \(\epsilon_{\min}\) = Minimum exploration probability.

**Example:**

Suppose:

- Initial epsilon = 1.0.
- Decay factor = 0.9.
- Minimum epsilon = 0.1.

The epsilon value decreases gradually:

| Episode | Epsilon |
|---|---:|
| 1 | 1.00 |
| 2 | 0.90 |
| 3 | 0.81 |
| 4 | 0.73 |
| 5 | 0.66 |
| Later | Approaches 0.10 |

## 13.6 Python Implementation

```python
import random

# Q-values for available actions
q_values = {
    "left": 5,
    "right": 10,
    "up": 7,
    "down": 3
}

epsilon = 0.2

def epsilon_greedy(q_values, epsilon):

    # Exploration
    if random.random() < epsilon:
        return random.choice(list(q_values.keys()))

    # Exploitation
    else:
        return max(q_values, key=q_values.get)


action = epsilon_greedy(q_values, epsilon)

print("Selected Action:", action)
```

**Explanation:**

- `q_values` stores the estimated value of each action.
- `epsilon` determines the exploration probability.
- `random.random()` generates a random number.
- `random.choice()` selects a random action.
- `max()` selects the action with the highest Q-value.

## 13.7 Advantages

1. Simple and easy to implement.
2. Balances exploration and exploitation.
3. Works well with Q-learning.
4. Requires very little computation.
5. Supports gradual reduction of exploration.

## 13.8 Limitations

1. Random exploration may select very poor actions.
2. It treats all random actions equally.
3. It may explore even when useful information has already been collected.
4. The performance depends on selecting a suitable epsilon value.

---

# 14. Dynamic Programming in Reinforcement Learning

## 14.1 Introduction

Dynamic Programming (DP) is a mathematical technique used to solve complex problems by dividing them into smaller subproblems.

In reinforcement learning, Dynamic Programming is used to calculate value functions and find optimal policies when the environment model is known.

It uses the Bellman Equation to repeatedly update the estimated values of states.

**Important requirement:**

Traditional Dynamic Programming methods require a known model of the environment, including transition probabilities and rewards.

## 14.2 Working of Dynamic Programming

1. Define the states and actions of the environment.
2. Obtain the transition probabilities.
3. Define the reward function.
4. Initialize the value function.
5. Apply Bellman equations to update state values.
6. Repeat the updates until the values converge.
7. Use the final values to determine an improved policy.

## 14.3 Types of Dynamic Programming Methods

Two important Dynamic Programming methods are:

1. Policy Iteration.
2. Value Iteration.

### A. Policy Iteration

Policy Iteration is an algorithm used to find an optimal policy by repeatedly evaluating and improving a policy.

It consists of two main steps:

1. Policy Evaluation.
2. Policy Improvement.

#### Step 1: Policy Evaluation

In this step, the agent calculates the value of each state by following the current policy.

The value function is updated using the Bellman Expectation Equation.

\[
V^\pi(s) =
\sum_a \pi(a \mid s)
\sum_{s'}P(s' \mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
\]

This process continues until the value function becomes sufficiently stable.

#### Step 2: Policy Improvement

After evaluating the current policy, the agent selects better actions based on the calculated state values.

The new policy selects actions that maximize expected future rewards.

\[
\pi_{\text{new}}(s) =
\arg\max_a
\sum_{s'}P(s' \mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
\]

#### Working of Policy Iteration

1. Initialize an arbitrary policy.
2. Evaluate the current policy.
3. Improve the policy using the calculated values.
4. Compare the new policy with the old policy.
5. If the policy changes, repeat the process.
6. If the policy becomes stable, stop.

**Flow:**

```text
       Start
         |
         v
 Initialize Policy
         |
         v
   Policy Evaluation
         |
         v
   Policy Improvement
         |
         v
  Is Policy Stable?
      /       \
    No         Yes
    |           |
    v           v
 Repeat      Stop
```

**Example:**

A robot is learning to reach a destination.

Initially, it may follow a random policy. After evaluating the rewards of different paths, it improves the policy to select paths with higher expected rewards.

### B. Value Iteration

Value Iteration is a Dynamic Programming algorithm that calculates optimal state values by repeatedly applying the Bellman Optimality Equation.

Unlike Policy Iteration, it does not require complete policy evaluation after every improvement.

**Mathematical Representation:**

\[
V_{k+1}(s) =
\max_a \sum_{s'}P(s' \mid s,a)
[R(s,a,s')+\gamma V_k(s')]
\]

Where:

- \(V_k(s)\) = Current state value.
- \(V_{k+1}(s)\) = Updated state value.
- \(P(s' \mid s,a)\) = Transition probability.
- \(R(s,a,s')\) = Immediate reward.
- \(\gamma\) = Discount factor.

**Working of Value Iteration:**

1. Initialize the value of every state, usually to zero.
2. Consider every possible action for each state.
3. Calculate the expected reward for each action.
4. Select the maximum expected value.
5. Update the state value.
6. Repeat until the values converge.
7. Extract the optimal policy from the final values.

**Example:**

A robot has three possible actions from its current position.

| Action | Expected Value |
|---|---:|
| Move Left | 5 |
| Move Right | 12 |
| Move Forward | 8 |

Value Iteration selects the maximum value, which is 12.

### 14.4 Difference Between Policy Iteration and Value Iteration

| Policy Iteration | Value Iteration |
|---|---|
| Alternates between policy evaluation and improvement | Directly updates values using Bellman Optimality |
| Evaluates a policy before improving it | Performs value updates in each iteration |
| May require fewer policy improvement steps | Often uses many value updates |
| Evaluation can be computationally expensive | Avoids full policy evaluation in every iteration |
| Stops when policy becomes stable | Stops when value changes become sufficiently small |

## 14.5 Advantages of Dynamic Programming

1. Provides a systematic method for finding optimal policies.
2. Uses mathematical value updates.
3. Can produce optimal solutions for suitable finite MDPs.
4. Provides the foundation for many reinforcement learning algorithms.
5. Policy Iteration and Value Iteration are well-defined methods for solving known MDPs.

## 14.6 Limitations of Dynamic Programming

1. Requires a known environment model.
2. Can be computationally expensive for large state spaces.
3. Requires storing state values.
4. Becomes difficult when the number of states and actions is extremely large.
5. Traditional methods are not directly suitable when transition probabilities are unknown.

---

# 15. Q-Learning Algorithm

## 15.1 Introduction

Q-Learning is a popular model-free reinforcement learning algorithm used to learn the optimal action-selection policy.

It is a form of Temporal Difference (TD) learning.

The agent learns the value of taking an action in a particular state by interacting with the environment and receiving rewards.

Unlike Dynamic Programming, Q-Learning does not require a complete model of the environment.

The agent learns through experience.

The algorithm stores learned action values in a structure called a Q-table.

## 15.2 What is Q-Value?

A Q-value represents the expected future reward obtained by taking a particular action in a particular state and then following an optimal policy.

It is represented as:

\[
Q(s,a)
\]

Where:

- \(s\) = Current state.
- \(a\) = Selected action.

A higher Q-value indicates that the action is estimated to provide a better long-term reward.

## 15.3 What is a Q-Table?

A Q-table is a table that stores Q-values for different state-action combinations.

Each row represents a state, and each column represents an available action.

**Example:**

| State | Left | Right | Up | Down |
|---|---:|---:|---:|---:|
| S1 | 2 | 5 | 3 | 1 |
| S2 | 4 | 8 | 2 | 3 |
| S3 | 6 | 3 | 7 | 2 |

For State S2:

- Left = 4.
- Right = 8.
- Up = 2.
- Down = 3.

The agent selects Right because it has the highest Q-value.

Initially, Q-values are often initialized to zero or another suitable value.

As the agent interacts with the environment, the Q-values are updated.

## 15.4 Q-Learning Update Rule

The most important part of Q-Learning is the Q-value update rule.

It updates the current Q-value using the reward received and the estimated best future Q-value.

**Mathematical Formula:**

\[
Q(s,a) \leftarrow Q(s,a) +
\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

Where:

- \(Q(s,a)\) = Current Q-value.
- \(\alpha\) = Learning rate.
- \(r\) = Immediate reward.
- \(\gamma\) = Discount factor.
- \(s'\) = Next state.
- \(a'\) = Possible action in the next state.
- \(\max_{a'}Q(s',a')\) = Maximum estimated Q-value in the next state.

### Explanation of Parameters

**1. Learning Rate (α)**

The learning rate determines how much new information influences the existing Q-value.

\[
0 \leq \alpha \leq 1
\]

- Low learning rate: Updates Q-values slowly.
- High learning rate: Updates Q-values quickly.
- A learning rate of zero prevents learning through updates.

**2. Discount Factor (γ)**

The discount factor determines the importance of future rewards.

\[
0 \leq \gamma \leq 1
\]

- Low gamma: Gives more importance to immediate rewards.
- High gamma: Gives more importance to future rewards.

**3. Immediate Reward (r)**

It is the reward received immediately after performing an action.

**4. Maximum Future Q-Value**

It represents the highest estimated value of the next state's available actions.

## 15.5 Understanding the Q-Learning Update Rule

The update rule can be divided into three parts.

**Step 1: Calculate the Target**

\[
\text{Target} = r+\gamma\max_{a'}Q(s',a')
\]

The target represents the new estimated value based on the immediate reward and the best expected future value.

**Step 2: Calculate Temporal Difference Error**

\[
\text{TD Error} = \text{Target}-Q(s,a)
\]

It measures the difference between the new target and the current Q-value.

**Step 3: Update the Q-Value**

\[
Q_{\text{new}}(s,a) =
Q_{\text{old}}(s,a)+\alpha(\text{TD Error})
\]

The Q-value is adjusted according to the learning rate.

## 15.6 Numerical Example of Q-Learning

Suppose an agent is in State S1 and selects Action A1.

The following information is given:

- Current Q-value = 5.
- Immediate reward = 10.
- Learning rate = 0.5.
- Discount factor = 0.9.
- Maximum Q-value of the next state = 8.

**Step 1: Write the Formula**

\[
Q_{\text{new}}(s,a) =
Q_{\text{old}}(s,a)+
\alpha[r+\gamma\max Q(s',a')-Q_{\text{old}}(s,a)]
\]

**Step 2: Substitute the Values**

\[
Q_{\text{new}} =
5+0.5[10+(0.9\times8)-5]
\]

**Step 3: Calculate the Future Reward**

\[
0.9\times8=7.2
\]

**Step 4: Calculate the TD Error**

\[
10+7.2-5=12.2
\]

**Step 5: Calculate the Updated Q-Value**

\[
Q_{\text{new}}=5+(0.5\times12.2)
\]

\[
Q_{\text{new}}=5+6.1
\]

\[
\boxed{Q_{\text{new}}=11.1}
\]

Therefore, the updated Q-value is 11.1.

## 15.7 Q-Learning Algorithm Steps

1. Initialize the Q-table with zeros or suitable initial values.
2. Set the learning rate, discount factor, and exploration probability.
3. Start a new episode.
4. Observe the current state.
5. Select an action using the epsilon-greedy strategy.
6. Perform the selected action.
7. Observe the next state and immediate reward.
8. Calculate the maximum Q-value of the next state.
9. Update the Q-value using the Q-learning update rule.
10. Set the next state as the current state.
11. Repeat until the episode terminates.
12. Start another episode and continue learning.
13. After sufficient training, use the learned Q-table to select actions.

## 15.8 Q-Learning Pseudocode

```text
Initialize Q(s, a) for all states and actions

For each episode:

    Initialize the starting state

    Repeat until the terminal state is reached:

        Select action using epsilon-greedy strategy

        Perform the selected action

        Observe:
            Reward
            Next state

        If next state is terminal:
            Target = Reward
        Else:
            Target = Reward + Gamma * Maximum Q-value of next state

        Update Q-value:

        Q(s, a) = Q(s, a) +
                  Alpha * (Target - Q(s, a))

        Set current state = next state

Return the learned Q-table
```

## 15.9 Terminal State Update

When the next state is terminal, there is no future action to consider.

Therefore, the future Q-value is zero.

The update becomes:

\[
Q(s,a) \leftarrow Q(s,a)+\alpha[r-Q(s,a)]
\]

This prevents the algorithm from adding future rewards after the episode has ended.

## 15.10 Python Implementation of Basic Q-Learning

The following example demonstrates Q-Learning in a simple environment with a fixed number of states.

```python
import numpy as np
import random

# Number of states and actions
states = 5
actions = 2

# Initialize Q-table
Q = np.zeros((states, actions))

# Parameters
alpha = 0.1
gamma = 0.9
epsilon = 0.2
episodes = 1000

# Goal state
goal_state = 4

for episode in range(episodes):

    state = 0

    while state != goal_state:

        # Epsilon-greedy action selection
        if random.random() < epsilon:
            action = random.randint(0, actions - 1)
        else:
            action = np.argmax(Q[state])

        # Environment transition
        if action == 0:
            next_state = max(0, state - 1)
        else:
            next_state = min(goal_state, state + 1)

        # Reward calculation
        if next_state == goal_state:
            reward = 10
        else:
            reward = -1

        # Q-learning update
        target = reward + gamma * np.max(Q[next_state])

        Q[state, action] += alpha * (
            target - Q[state, action]
        )

        state = next_state

print("Learned Q-Table:")
print(Q)

# Display best action for each state
for state in range(states):
    best_action = np.argmax(Q[state])

    if best_action == 0:
        action_name = "Left"
    else:
        action_name = "Right"

    print("State:", state, "Best Action:", action_name)
```

**Explanation:**

1. NumPy is used to create and manage the Q-table.
2. Five states and two possible actions are defined.
3. The Q-table is initialized with zeros.
4. The agent starts from State 0.
5. It can move left or right.
6. Reaching State 4 gives a positive reward.
7. Other movements receive a small penalty.
8. The Q-value is updated after each action.
9. After training, the Q-table contains learned action values.
10. The highest-valued action can be selected for each state.

**Expected Result:**

The agent gradually learns that moving right is the useful action for reaching the goal state.

*Note: This is a small illustrative environment. It is designed to demonstrate the Q-learning update process rather than model a complex real-world environment.*

## 15.11 Advantages of Q-Learning

1. Model-free algorithm: Does not require prior knowledge of the environment's transition model.
2. Simple implementation: Can be implemented using a Q-table.
3. Learns through experience: Improves decisions using rewards and penalties.
4. Supports exploration: Can be combined with epsilon-greedy strategy.
5. Off-policy learning: Learns the optimal action values independently of the behavior policy used to explore.
6. Useful for sequential decision-making: Suitable for tasks such as games and navigation.

## 15.12 Limitations of Q-Learning

1. Large Q-table: Requires significant memory when the state-action space is large.
2. Slow learning: May require many interactions to learn a good policy.
3. Discrete state limitation: Basic tabular Q-learning is most suitable for discrete state and action spaces.
4. Exploration difficulty: Choosing a suitable exploration strategy can be challenging.
5. Reward dependency: Poorly designed rewards can result in undesirable behavior.
6. Convergence conditions: Convergence to optimal values requires suitable assumptions, including sufficient exploration and appropriate learning rates.

## 15.13 Applications of Q-Learning

- Game playing.
- Robot navigation.
- Traffic signal control.
- Resource allocation.
- Automated decision-making.
- Simple pathfinding problems.

---

# 16. Simple Reinforcement Learning for Game Playing – Tic-Tac-Toe

## 16.1 Introduction

Tic-Tac-Toe is a simple two-player game played on a 3 × 3 grid.

Two players use different symbols:

- Player X.
- Player O.

Players take turns placing their symbols in empty cells.

The objective is to place three identical symbols in a horizontal, vertical, or diagonal line.

The game is useful for understanding reinforcement learning because it contains:

- A clearly defined state.
- A set of available actions.
- Rewards and penalties.
- Winning and losing conditions.
- Repeated decision-making.

A reinforcement learning agent can learn to play Tic-Tac-Toe by playing many games and improving its strategy based on the results.

## 16.2 Objective of the Game

The objective is to create a line of three identical symbols before the opponent.

A player wins by placing three symbols in:

1. Any horizontal row.
2. Any vertical column.
3. Either diagonal.

If all nine cells are occupied and no player has won, the game ends in a draw.

## 16.3 Components of Tic-Tac-Toe in Reinforcement Learning

The Tic-Tac-Toe game can be represented as a reinforcement learning problem.

### 1. Agent

The agent is the AI player that learns how to play the game.

For example, the agent can be Player X.

### 2. Environment

The environment is the Tic-Tac-Toe game board and its rules.

It controls the game state and determines whether a move results in a win, loss, or draw.

### 3. State

The state represents the current arrangement of symbols on the board.

A board contains nine cells.

Each cell can have three possible values:

- X.
- O.
- Empty.

For example:

```text
 X | O | X
-----------
 O | X | _
-----------
 _ | O | _
```

This arrangement represents the current state of the game.

### 4. Actions

An action represents placing the agent's symbol in an empty cell.

For a 3 × 3 board, there are initially nine possible actions.

As the game progresses, the number of available actions decreases.

### 5. Reward

The reward function provides feedback based on the outcome of the game.

A simple reward system is:

| Game Outcome | Reward |
|---|---:|
| Agent wins | +1 |
| Agent loses | -1 |
| Draw | 0 |

The agent learns to select moves that increase its chances of winning.

### 6. Policy

The policy determines which empty cell the agent should select for its next move.

During training, the agent may use an epsilon-greedy strategy.

After training, it can select the action with the highest Q-value.

### 7. Q-Table

The Q-table stores the estimated value of different moves in different board states.

It helps the agent identify which move is more beneficial.

## 16.4 Working of Reinforcement Learning in Tic-Tac-Toe

The learning process takes place through repeated games.

**Step 1: Initialize the Q-Table**

The agent initially has little or no knowledge of the game.

Q-values are initialized to zero or suitable initial values.

**Step 2: Observe the Board**

The agent observes the current board arrangement.

The board arrangement is treated as the current state.

**Step 3: Select an Action**

The agent selects an empty cell using the epsilon-greedy strategy.

It may explore a random move or exploit the move with the highest Q-value.

**Step 4: Perform the Move**

The agent places its symbol in the selected cell.

**Step 5: Opponent's Move**

The opponent places its symbol in an available cell.

**Step 6: Check the Game Result**

The environment checks whether:

- The agent has won.
- The opponent has won.
- The game is a draw.
- The game should continue.

**Step 7: Calculate Reward**

The agent receives a reward based on the result.

**Step 8: Update Q-Values**

The agent updates its learned Q-values using the Q-learning update rule.

**Step 9: Repeat Training**

The agent plays many games and gradually improves its decision-making strategy.

## 16.5 Winning Conditions

There are eight possible winning combinations in Tic-Tac-Toe.

**Horizontal:**

```text
X | X | X
---------
_ | _ | _
---------
_ | _ | _
```

**Vertical:**

```text
X | _ | _
---------
X | _ | _
---------
X | _ | _
```

**Diagonal:**

```text
X | _ | _
---------
_ | X | _
---------
_ | _ | X
```

The same winning conditions apply to Player O.

## 16.6 Reward Function

A simple reward function for the agent is:

\[
R(s) =
\begin{cases}
+1, & \text{if the agent wins} \\
-1, & \text{if the agent loses} \\
0, & \text{if the game is a draw}
\end{cases}
\]

The agent uses this feedback to improve its future moves.

## 16.7 Q-Learning Update in Tic-Tac-Toe

The agent updates its Q-values after observing the outcome of its move and the resulting game state.

The general Q-learning update rule is:

\[
Q(s,a) \leftarrow Q(s,a)+
\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

Where:

- \(s\) = Current board state.
- \(a\) = Move selected by the agent.
- \(r\) = Reward received.
- \(s'\) = Next decision state of the agent.
- \(\alpha\) = Learning rate.
- \(\gamma\) = Discount factor.

If the game ends after the move, there is no future value to consider.

## 16.8 Python Implementation – Tic-Tac-Toe with Q-Learning

The following implementation trains an agent playing as X against a random opponent playing as O.

The agent learns from completed games and updates the Q-values of the moves it actually performed.

```python
import random
from collections import defaultdict

# Initialize Q-table
Q = defaultdict(float)

# Learning parameters
alpha = 0.5
gamma = 0.9
epsilon = 0.2

# Winning combinations
WINNING_COMBINATIONS = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6)
]


# Check winner
def check_winner(board):

    for a, b, c in WINNING_COMBINATIONS:

        if board[a] == board[b] == board[c] != " ":
            return board[a]

    return None


# Check draw
def is_draw(board):

    return " " not in board and check_winner(board) is None


# Get available actions
def available_actions(board):

    return [
        i for i in range(9)
        if board[i] == " "
    ]


# Convert board to state
def get_state(board):

    return tuple(board)


# Epsilon-greedy action selection
def choose_action(state, actions, explore=True):

    if explore and random.random() < epsilon:
        return random.choice(actions)

    values = [
        Q[(state, action)]
        for action in actions
    ]

    best_value = max(values)

    best_actions = [
        action
        for action, value in zip(actions, values)
        if value == best_value
    ]

    return random.choice(best_actions)


# Update Q-values after a game
def update_q_values(transitions, final_reward):

    future_value = 0

    for state, action in reversed(transitions):

        target = final_reward + gamma * future_value

        old_value = Q[(state, action)]

        Q[(state, action)] = old_value + alpha * (
            target - old_value
        )

        future_value = Q[(state, action)]


# Train the agent
def train_agent(episodes=10000):

    results = {
        "wins": 0,
        "losses": 0,
        "draws": 0
    }

    for episode in range(episodes):

        board = [" "] * 9

        transitions = []

        while True:

            # Agent plays X
            state = get_state(board)

            actions = available_actions(board)

            action = choose_action(state, actions)

            transitions.append((state, action))

            board[action] = "X"

            # Check agent win
            if check_winner(board) == "X":

                update_q_values(transitions, 1)

                results["wins"] += 1

                break

            # Check draw
            if is_draw(board):

                update_q_values(transitions, 0)

                results["draws"] += 1

                break

            # Opponent plays O randomly
            opponent_action = random.choice(
                available_actions(board)
            )

            board[opponent_action] = "O"

            # Check opponent win
            if check_winner(board) == "O":

                update_q_values(transitions, -1)

                results["losses"] += 1

                break

            # Check draw after opponent move
            if is_draw(board):

                update_q_values(transitions, 0)

                results["draws"] += 1

                break

    return results


# Train the agent
results = train_agent(10000)

print("Training Completed")

print("Wins:", results["wins"])
print("Losses:", results["losses"])
print("Draws:", results["draws"])


# Play against the trained agent
def play_game():

    board = [" "] * 9

    while True:

        # Display board
        print()

        for i in range(0, 9, 3):

            print(" | ".join(board[i:i+3]))

            if i < 6:
                print("---------")

        # Human plays O
        try:
            human_move = int(
                input("Enter your move (0-8): ")
            )

            if human_move not in available_actions(board):
                print("Invalid move. Try again.")
                continue

        except ValueError:
            print("Enter a valid number.")
            continue

        board[human_move] = "O"

        if check_winner(board) == "O":
            print("You win!")
            break

        if is_draw(board):
            print("Game Draw!")
            break

        # Agent plays X
        state = get_state(board)

        actions = available_actions(board)

        agent_move = choose_action(
            state,
            actions,
            explore=False
        )

        board[agent_move] = "X"

        print("Agent selected position:", agent_move)

        if check_winner(board) == "X":
            print("Agent wins!")
            break

        if is_draw(board):
            print("Game Draw!")
            break


# Start the game
play_game()
```

### Explanation of the Code

**1. Q-Table Initialization**

```python
Q = defaultdict(float)
```

The Q-table stores the estimated value of every state-action combination.

New entries automatically receive an initial value of zero.

**2. Learning Parameters**

```python
alpha = 0.5
gamma = 0.9
epsilon = 0.2
```

These values control learning, future rewards, and exploration.

**3. Winning Combinations**

```python
WINNING_COMBINATIONS = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6)
]
```

These combinations represent the possible horizontal, vertical, and diagonal winning lines.

**4. State Representation**

```python
def get_state(board):
    return tuple(board)
```

The board is converted into a tuple so that it can be used as a Q-table key.

**5. Action Selection**

```python
def choose_action(state, actions, explore=True):
```

This function uses the epsilon-greedy strategy.

It either selects a random available move or chooses the move with the highest estimated Q-value.

**6. Q-Value Update**

```python
def update_q_values(transitions, final_reward):
```

This function updates the Q-values of the agent's recorded moves after the game ends.

It processes the recorded transitions backward so that later rewards can influence earlier decisions.

**7. Training**

```python
results = train_agent(10000)
```

The agent plays 10,000 training games against a random opponent.

It improves its strategy using the results of these games.

**8. Playing Against the Agent**

```python
play_game()
```

After training, a human can play against the learned agent.

The agent selects moves using the learned Q-table without random exploration.

### Expected Output

The exact results depend on random moves and training behavior.

A typical training summary looks like:

```text
Training Completed

Wins: [Number of wins]
Losses: [Number of losses]
Draws: [Number of draws]

Enter your move (0-8):
```

The agent then selects its move based on the learned Q-values.

*Note:* This is a basic educational implementation. It uses a random opponent and a simple reward scheme; it is not guaranteed to learn an unbeatable Tic-Tac-Toe strategy.

## 16.9 Advantages of Reinforcement Learning in Tic-Tac-Toe

1. Helps understand the basic concepts of reinforcement learning.
2. Demonstrates learning through trial and error.
3. Shows how rewards influence future decisions.
4. Demonstrates the use of Q-tables.
5. Explains the exploration-exploitation trade-off.
6. Provides a simple example of an intelligent game-playing agent.

## 16.10 Limitations

1. The agent requires repeated games for training.
2. A random opponent may not provide sufficient experience against advanced strategies.
3. The Q-table may become large for more complex games.
4. Training results depend on reward design and learning parameters.
5. The agent may not immediately learn the best possible strategy.

---

# 17. Important Mathematical Formulas – Quick Reference

## 17.1 Markov Decision Process

\[
MDP = (S,A,P,R,\gamma)
\]

## 17.2 Markov Property

\[
P(S_{t+1}\mid S_t,A_t,S_{t-1},\ldots,S_0)
=
P(S_{t+1}\mid S_t,A_t)
\]

## 17.3 Discounted Return

\[
G_t = \sum_{k=0}^{\infty}\gamma^kR_{t+k+1}
\]

## 17.4 State Value Function

\[
V^\pi(s)=E_\pi[G_t\mid S_t=s]
\]

## 17.5 Action Value Function

\[
Q^\pi(s,a)=E_\pi[G_t\mid S_t=s,A_t=a]
\]

## 17.6 Relationship Between V and Q

\[
V^\pi(s)=\sum_a\pi(a\mid s)Q^\pi(s,a)
\]

## 17.7 Bellman Expectation Equation

\[
V^\pi(s)=
\sum_a\pi(a\mid s)
\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
\]

## 17.8 Bellman Optimality Equation

\[
V^*(s)=
\max_a\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V^*(s')]
\]

## 17.9 Optimal Policy

\[
\pi^*(s)=\arg\max_a Q^*(s,a)
\]

## 17.10 Epsilon-Greedy Strategy

\[
P(\text{Exploration})=\epsilon
\]

\[
P(\text{Exploitation})=1-\epsilon
\]

## 17.11 Epsilon Decay

\[
\epsilon_{\text{new}}=
\max(\epsilon_{\min},\epsilon_{\text{old}}\times d)
\]

## 17.12 Value Iteration

\[
V_{k+1}(s)=
\max_a\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V_k(s')]
\]

## 17.13 Policy Improvement

\[
\pi_{\text{new}}(s)=
\arg\max_a\sum_{s'}P(s'\mid s,a)
[R(s,a,s')+\gamma V^\pi(s')]
\]

## 17.14 Q-Learning Update Rule

\[
Q(s,a)\leftarrow Q(s,a)+
\alpha[r+\gamma\max_{a'}Q(s',a')-Q(s,a)]
\]

## 17.15 Temporal Difference Error

\[
\text{TD Error}=
r+\gamma\max_{a'}Q(s',a')-Q(s,a)
\]

## 17.16 Q-Learning Terminal State Update

\[
Q(s,a)\leftarrow Q(s,a)+\alpha[r-Q(s,a)]
\]

## 17.17 Tic-Tac-Toe Reward Function

\[
R(s)=
\begin{cases}
+1, & \text{if the agent wins}\\
-1, & \text{if the agent loses}\\
0, & \text{if the game is a draw}
\end{cases}
\]

---

# 18. Important Differences for Examination

## 18.1 Model-Based vs Model-Free Reinforcement Learning

| Model-Based RL | Model-Free RL |
|---|---|
| Uses a model of the environment | Does not require a complete environment model |
| Uses transition and reward information | Learns directly from experience |
| Can plan using predicted outcomes | Learns from actual interactions |
| Dynamic Programming is a common example | Q-Learning is a common example |

## 18.2 Policy Iteration vs Q-Learning

| Policy Iteration | Q-Learning |
|---|---|
| Dynamic Programming method | Model-free reinforcement learning algorithm |
| Requires a known MDP model | Does not require a known transition model |
| Evaluates and improves policies | Updates state-action values |
| Uses Bellman Expectation and Optimality equations | Uses the Q-learning update rule |
| Suitable for problems with manageable known models | Useful when the environment model is unknown |

## 18.3 State Value Function vs Optimal State Value Function

| State Value Function | Optimal State Value Function |
|---|---|
| Evaluates a state under a particular policy | Evaluates a state under the best possible policy |
| Represented as \(V^\pi(s)\) | Represented as \(V^*(s)\) |
| Depends on the selected policy | Represents the maximum achievable expected return |

---

# 19. Advantages and Disadvantages of Reinforcement Learning

## Advantages

1. **No Labeled Dataset Required:** Learns from rewards and interaction instead of requiring labeled examples for every decision.
2. **Learning Through Experience:** Improves its behavior by observing the results of actions.
3. **Long-Term Optimization:** Considers future rewards rather than focusing only on immediate outcomes.
4. **Adaptive Decision-Making:** Can improve its strategy as it collects more experience.
5. **Automation:** Helps automate complex sequential decision-making problems.
6. **Wide Range of Applications:** Can be applied to robotics, games, traffic management, and resource allocation.

## Disadvantages

1. **High Computational Requirements:** Training may require significant processing power.
2. **Long Training Time:** Complex problems may require many interactions.
3. **Reward Design Difficulty:** Poor reward functions can lead to undesirable behavior.
4. **Exploration Risks:** Random actions may be unsafe in real-world environments.
5. **Large State Spaces:** Traditional Q-tables become impractical for very large problems.
6. **Difficult Debugging:** It may be difficult to understand why an agent selected a particular action.
7. **Limited Generalization:** An agent may perform poorly in environments different from its training environment.

---

# 20. Summary

Reinforcement Learning is a Machine Learning approach in which an agent learns to make decisions by interacting with an environment and receiving rewards or penalties.

The important concepts covered in this unit are:

- Reinforcement Learning and its need.
- Components such as agent, environment, state, action, reward, policy, and value function.
- Comparison of supervised, unsupervised, and reinforcement learning.
- Applications and challenges of reinforcement learning.
- Markov Decision Process and the Markov Property.
- Episodic and continuing tasks.
- Policy, state value function, and action value function.
- Bellman Expectation and Bellman Optimality equations.
- Optimal policy.
- Exploration and exploitation.
- Epsilon-greedy strategy.
- Dynamic Programming, Policy Iteration, and Value Iteration.
- Q-Learning algorithm and its update rule.
- Application of reinforcement learning to Tic-Tac-Toe.

Reinforcement Learning is especially useful for problems where an intelligent agent must learn an effective sequence of decisions through experience and maximize long-term rewards.

---

# 21. Quick Revision Table

| Topic | Key Point |
|---|---|
| Reinforcement Learning | Learning through interaction and rewards |
| Agent | Decision-maker |
| Environment | World in which the agent operates |
| State | Current situation |
| Action | Decision taken by the agent |
| Reward | Feedback received |
| Policy | Strategy for selecting actions |
| Value Function | Estimates future rewards |
| MDP | Mathematical model for sequential decision-making |
| Markov Property | Future depends on current state and action |
| Episodic Task | Has a terminal state |
| Continuing Task | No natural terminal state |
| State Value | Expected return from a state |
| Action Value | Expected return from a state-action pair |
| Bellman Equation | Current value expressed using reward and future value |
| Optimal Policy | Policy that maximizes expected return |
| Exploration | Trying new actions |
| Exploitation | Using known good actions |
| Epsilon-Greedy | Balances exploration and exploitation |
| Dynamic Programming | Solves known MDPs using value updates |
| Policy Iteration | Policy evaluation and improvement |
| Value Iteration | Repeated Bellman optimality updates |
| Q-Learning | Model-free learning of optimal action values |
| Q-Table | Stores state-action values |
| Tic-Tac-Toe | Example of reinforcement learning for game playing |

