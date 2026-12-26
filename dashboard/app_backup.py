with monitoring_tab:
    section("Model and data monitoring","⌁")
    st.markdown('<div class="page-intro">Inspect incoming feature distributions for statistical drift. Drift is a screening signal, not proof that model accuracy has declined.</div>',unsafe_allow_html=True)
    if st.button("Run feature drift analysis"):
        with st.spinner("Analyzing recent weather feature distributions..."):
            try:
                st.session_state["drift_result"]=run_drift_agent()
                st.session_state["drift_error"]=None
            except Exception as error:
                st.session_state["drift_error"]=str(error)
    if st.session_state.get("drift_error"):
        st.error(f"Drift analysis failed: {st.session_state['drift_error']}")
    drift=st.session_state.get("drift_result")
    if drift:
        d1,d2,d3=st.columns(3)
        d1.metric("Features tested",drift.get("features_tested",len(drift.get("results",[]))))
        d2.metric("Drifted features",drift.get("drifted_features",0))
        d3.metric("Stable features",drift.get("stable_features",0))
        if drift.get("retraining_recommendation"):
            st.warning("Statistical drift was detected. Review feature-level results and evaluate model performance before deciding whether to retrain.")
        else:
            st.success("No retraining recommendation was raised by this drift screen.")
        result=drift.get("results")
        if isinstance(result,pd.DataFrame):
            st.dataframe(result,use_container_width=True,hide_index=True)
        elif result is not None:
            st.write(result)
    else:
        st.info("Run the analysis to view recent feature-drift results.")

st.markdown("""
<div class="footer">
  🌸 <b>AgentWeather</b> · Karachi, Pakistan<br>
  AI-powered weather intelligence · Model-generated forecast estimates<br>
  AQI attribution: World Air Quality Index (WAQI/AQICN)
</div>
""",unsafe_allow_html=True)
