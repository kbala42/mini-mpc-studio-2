import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
import scipy.linalg as la

# -----------------------------
# Page Config & The Hook
# -----------------------------
st.set_page_config(page_title="Case 10: The Economical Mastermind", page_icon="⚖️", layout="wide")

st.title("⚖️ Case 10: The Economical Mastermind")
st.markdown("""
**Role:** Mediator Watson.
At opposite ends of the table are the **Impatient Boss ($Q$)** and the **Stingy Accountant ($R$)**.
The LQR algorithm is a mathematical genius that ended this fight. But can you negotiate better than it?
""")
st.markdown("---")

# -----------------------------
# 1. Sidebar - The Negotiation Table
# -----------------------------
st.sidebar.header("🕵️‍♂️ Detective Desk")

# Mod Selection
mode = st.sidebar.radio(
    "Select Operating Mode:",
    ["Autopilot (LQR Analysis)", "⚔️ DUEL: Man vs. Machine"]
)

st.sidebar.markdown("---")
st.sidebar.subheader("🎛️ Budget Parameters")

# Physical Parameters
m = 1.0  # kg
dt = 0.05

# Q - Boss
q_pos = st.sidebar.select_slider(
    "1. The Boss's Anger (Q - Penalty for Mistakes)",
    options=[0.1, 1.0, 10.0, 50.0, 100.0, 500.0, 1000.0],
    value=10.0,
    help="The boss is shouting: 'The customer is waiting!' (High Q = Aggressive Driving)"
)

# R - Accountant
r_val = st.sidebar.select_slider(
    "2. Status of the Entry (R - Fuel Penalty)",
    options=[0.01, 0.1, 0.5, 1.0, 5.0, 10.0, 100.0],
    value=1.0,
    help="The accountant is crying: 'The battery is too expensive!' (High R = Lazy Driving)"
)

# Q_vel - Porcelain (Advanced Settings - Story Integration)
with st.sidebar.expander("📦 Shipping Details (Advanced)"):
    st.info("There are antique porcelains in the box! We don't want them to be shaken.")
    q_vel = st.slider(
        "Porcelain Sensitivity (Q_vel)",
        min_value=0.0, max_value=10.0, value=0.1, step=0.1,
        help="Increasing this value will help the drone avoid sudden speed changes (Elegance Score)."
    )

# -----------------------------
# 2. LQR Engine (The Math)
# -----------------------------
A_d = np.array([[1.0, dt], [0.0, 1.0]])
B_d = np.array([[0.0], [dt/m]])

Q_mat = np.array([[q_pos, 0], [0, q_vel]])
R_mat = np.array([[r_val]])

# Solve Riccati (LQR Optimal Gains)
try:
    P = la.solve_discrete_are(A_d, B_d, Q_mat, R_mat)
    K_lqr = la.inv(R_mat + B_d.T @ P @ B_d) @ (B_d.T @ P @ A_d)
    kx_opt = K_lqr[0, 0]
    kv_opt = K_lqr[0, 1]
except Exception as e:
    st.error(f"Mathematical Error: {e}")
    st.stop()

# -----------------------------
# 3. Duel Logic (Man vs Machine)
# -----------------------------
if mode == "⚔️ DUEL: Man vs. Machine":
    st.sidebar.markdown("---")
    st.sidebar.warning("🥊 **Manual Control Panel**")
    st.sidebar.write(f"Values found by LQR: Kx={kx_opt:.2f}, Kv={kv_opt:.2f}")
    
    user_kx = st.sidebar.slider("Your Kx Value", 0.0, 20.0, kx_opt, 0.1)
    user_kv = st.sidebar.slider("Your kv Value", 0.0, 10.0, kv_opt, 0.1)
    
    K_user = np.array([[user_kx, user_kv]])
    current_K = K_user
    controller_name = "Your Controller"
else:
    current_K = K_lqr
    controller_name = "Sherlock's LQR"

# -----------------------------
# 4. Simulation Engine
# -----------------------------
t_max = 10.0
n_steps = int(t_max / dt)
t = np.linspace(0, t_max, n_steps)

x = np.zeros(n_steps)
v = np.zeros(n_steps)
# FIX: np.zero -> np.zeros
u = np.zeros(n_steps)
cost_history = np.zeros(n_steps)

x_target = 1.0 
x[0] = 0.0    

for k in range(n_steps - 1):
    error_state = np.array([[x[k] - x_target], [v[k]]])
    
    # Apply Control (User or LQR)
    u_val = -current_K @ error_state
    u[k] = u_val[0, 0]
    
    # Physics Update
    X_k = np.array([[x[k]], [v[k]]])
    X_next = A_d @ X_k + B_d * u[k]
    x[k+1] = X_next[0, 0]
    v[k+1] = X_next[1, 0]
    
    # Cost Calculation (The Ledger)
    step_cost = (error_state.T @ Q_mat @ error_state)[0, 0] + (u[k]**2 * r_val)
    cost_history[k] = step_cost

total_cost = np.sum(cost_history)

# -----------------------------
# 5. Visualization & Duel Results
# -----------------------------
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"📍 Flight Chart: {controller_name}")
    fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    
    ax[0].plot(t, x, 'b-', linewidth=2, label="Drone")
    ax[0].axhline(x_target, color='r', linestyle='--', label="Target")
    ax[0].set_ylabel("Position (m)")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend()
    
    ax[1].plot(t, u, 'g-', linewidth=2, label="Engine Power")
    ax[1].fill_between(t, u, color='green', alpha=0.1)
    ax[1].set_ylabel("Power (Newton)")
    ax[1].grid(True, alpha=0.3)
    
    st.pyplot(fig)

with col2:
    st.subheader("📝 Holmes's Notebook (Results)")
    
    if mode == "⚔️ DUEL: Man vs. Machine":
        # Calculate the cost of the LQR as a reference
        x_l, v_l = 0.0, 0.0
        lqr_cost = 0.0
        for k in range(n_steps - 1):
            err = np.array([[x_l - x_target], [v_l]])
            u_l = (-K_lqr @ err)[0, 0]
            # Basit Euler integrasyonu
            x_l_next = (A_d @ np.array([[x_l], [v_l]]) + B_d * u_l)
            x_l, v_l = x_l_next[0,0], x_l_next[1,0]
            lqr_cost += (err.T @ Q_mat @ err)[0, 0] + (u_l**2 * r_val)
            
        st.metric("🤖 LQR Cost (Target)", f"{lqr_cost:.1f}")
        st.metric("👤 Your Cost", f"{total_cost:.1f}",
                  delta=f"{lqr_cost - total_cost:.1f}", delta_color="inverse")
        
        diff = total_cost - lqr_cost
        if diff < 1.0:
            st.balloons()
            st.success("🏆 AMAZING! You tied with the machine!")
        else:
            st.warning(f"LQR beat you by {diff:.1f} points.")
            st.info("💡 Watson, LQR calculates infinite possibilities. You can't beat it, you can only get close.")
            
    else:
        st.metric("Total Cost (J)", f"{total_cost:.1f}")
        
    st.markdown("---")
    st.markdown("### 🥧 Cost Pie")
    err_sum = np.sum((x - x_target)**2) * q_pos
    eff_sum = np.sum(u**2) * r_val
    vel_sum = np.sum(v**2) * q_vel
    
    fig2, ax2 = plt.subplots(figsize=(3, 3))
    ax2.pie([err_sum, eff_sum, vel_sum], labels=['Position Error', 'Fuel', 'Vibration'],
            autopct='%1.1f%%', colors=['#ff9999', '#66b3ff', '#99ff99'], startangle=90)
    st.pyplot(fig2)

    if q_vel > 2.0:
        # FIX: Missing closing quote
        st.caption("📦 Note: Due to the high 'Shake' penalty, the drone moves much more smoothly (and slowly).")