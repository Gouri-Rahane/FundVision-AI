import streamlit as st
import app
import plotly.express as px

st.set_page_config(page_title="FundVision AI", layout="wide")

df = app.df

# =========================
# SIDEBAR
# =========================
st.sidebar.title("📊 FundVision AI")

page = st.sidebar.radio("Navigation", [
    "Dashboard",
    "Data Table",
    "AI Assistant"
])

st.sidebar.markdown("---")
st.sidebar.caption("Smart Mutual Fund Analytics 🚀")

# =========================
# DASHBOARD
# =========================
if page == "Dashboard":

    st.title("📊 Fund Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Avg Return", round(df["returns"].mean(), 3))
    c2.metric("Max NAV", df["nav"].max())
    c3.metric("Min NAV", df["nav"].min())
    c4.metric("Total Records", len(df))

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        fig = px.line(df, x="date", y="nav", color="fund_name", title="NAV Trend")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(
            df.groupby("fund_name")["returns"].mean().reset_index(),
            x="returns", y="fund_name",
            orientation='h',
            title="Average Returns"
        )
        st.plotly_chart(fig, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        fig = px.pie(df, names="risk", title="Risk Distribution")
        st.plotly_chart(fig, use_container_width=True)

    with col4:
        st.markdown("""
        ### 💡 Insights
        - High risk → High returns (usually)
        - Low risk → Stable returns
        - Diversification is key
        """)

# =========================
# DATA TABLE
# =========================
elif page == "Data Table":

    st.title("📋 Data Table")

    search = st.text_input("🔍 Search anything")

    temp = df.copy()

    if search:
        temp = df[df.apply(lambda row: row.astype(str).str.contains(search, case=False).any(), axis=1)]

    st.dataframe(temp, use_container_width=True)

# =========================
# AI ASSISTANT
# =========================
elif page == "AI Assistant":

    st.title("🤖 Fund AI Assistant")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # DISPLAY CHAT
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    # INPUT
    prompt = st.chat_input("Ask about funds...")

    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.write(prompt)

        reply, data, chart = app.process_query(prompt)

        st.session_state.messages.append({"role": "assistant", "content": reply})

        with st.chat_message("assistant"):
            st.write(reply)
            
            if data is not None:
                st.dataframe(data, use_container_width=True)
                plot_df = data
            else:
                plot_df = df  # fallback to full dataset

# =========================
# 📊 AUTO GRAPH GENERATION
# =========================
           

            plot_df = data if data is not None else df

            if chart:
                try:
                    x = chart.get("x")
                    y = chart.get("y")
                    chart_type = chart.get("type")
                    group = chart.get("group_by")

        # 🔥 AUTO FIX INVALID COLUMN
                    if y not in plot_df.columns:
                        if "return" in y:
                            y = "returns"
                        elif "nav" in y:
                            y = "nav"

                    if chart_type == "line":
                        fig = px.line(plot_df, x=x, y=y, color=group)

                    elif chart_type == "bar":
            # handle avg case safely
                        if y == "returns":
                            temp = plot_df.groupby("fund_name")["returns"].mean().reset_index()
                            fig = px.bar(temp, x="fund_name", y="returns")
                        else:
                            fig = px.bar(plot_df, x=x, y=y)

                    elif chart_type == "pie":
                        temp = plot_df["risk"].value_counts().reset_index()
                        temp.columns = ["risk", "count"]
                        fig = px.pie(temp, names="risk", values="count")

                    st.plotly_chart(fig, use_container_width=True)

                except Exception as e:
                    st.warning(f"Chart error: {e}")