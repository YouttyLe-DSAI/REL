import gym
import numpy as np
import time
import sys
import os
from q_table import Qtable, discretize_state
from q_agent import QLearner

def main():
    print("=================================================================")
    print("     VISUAL DEMO FOR REINFORCEMENT LEARNING (CARTPOLE-V1)")
    print("=================================================================")
    print("Algorithm: Q-Learning")
    print("Optimal Hyperparameters: Alpha=0.1, Gamma=0.995, Epsilon=0.2")
    print("The system will train the agent for 2000 episodes (~20 seconds).")
    print("Then a GUI window will open showing the agent balancing the pole live!")
    print("-----------------------------------------------------------------")
    
    input("Press Enter to start training and run the demo...")
    
    # Khởi tạo môi trường
    env = gym.make('CartPole-v1')
    np.random.seed(2)
    
    # Khởi tạo Q-table và Agent
    q_table, bins = Qtable(env.observation_space, env.action_space, 20)
    q_learner = QLearner(alpha=0.1, gamma=0.995, epsilon=0.2, q_table=q_table, bins=bins, env=env, seed=2)
    
    # Huấn luyện
    print("\n--- Starting Training ---")
    q_learner.learn(num_episodes=2000, num_steps=500)
    print("\nTraining COMPLETED!")
    
    # Mở cửa sổ demo trực quan (Render mode: human)
    print("\n--- Starting Live Visual Demo ---")
    print("Opening the Pygame graphical window...")
    print("The agent will balance the pole for 5 consecutive episodes.")
    print("Press Ctrl+C in this terminal window to stop early.")
    
    demo_env = gym.make('CartPole-v1', render_mode='human')
    
    try:
        for episode in range(20):
            state, _ = demo_env.reset(seed=100 + episode)
            state_discrete = discretize_state(state, bins)
            total_reward = 0
            
            print(f"\nEpisode {episode + 1}/5:")
            
            for step in range(500):
                demo_env.render()
                
                # Sử dụng chính sách khai thác hoàn toàn (exploitation) để demo hành động tốt nhất
                action = np.argmax(q_learner.q_table[state_discrete[0], state_discrete[1], state_discrete[2], state_discrete[3]])
                
                # Thực hiện hành động
                state, reward, done = demo_env.step(action)[:3]
                state_discrete = discretize_state(state, bins)
                total_reward += reward
                
                # Giới hạn tốc độ hiển thị để người dùng dễ quan sát
                time.sleep(0.015)
                
                if done:
                    print(f" -> Balanced for {step + 1} steps. Total Reward: {total_reward}")
                    break
            
            time.sleep(1.0) # Dừng 1 giây giữa các episode
            
    except KeyboardInterrupt:
        print("\nDemo stopped by user.")
    finally:
        demo_env.close()
        print("\nDemo finished! Thank you for watching.")

if __name__ == "__main__":
    main()
