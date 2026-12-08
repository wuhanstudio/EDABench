import os
from pathlib import Path

import streamlit as st

import os 
import re
import json
import shutil
import pandas as pd
from natsort import natsorted

# Streamlit
import streamlit as st

# Job Sumission
from redis import Redis
from rq import Queue
from rq.job import Job

from job import submit_mlflow

def is_valid_string(s):
    # This regular expression matches strings that contain only letters, numbers, and hyphens, without spaces
    pattern = r'^[A-Za-z0-9-]+$'
    return bool(re.match(pattern, s))

@st.fragment(run_every=10)
def monitor_jobs():
    q = Queue(connection=Redis())
    output = ""
    for i, id in enumerate(q.started_job_registry.get_job_ids()):
        job = Job.fetch(id=id, connection=Redis())

        # Regular expression to extract the value of run_name
        match = re.search(r"run_name='([^']*)'", job.description)
        if match:
            output = output + "Task " + str(i)  + "\t"
            run_name = match.group(1)
            output = output + run_name + "\t"
            output = output + "Sumitted at " + str(job.started_at) + "\n" 

    st.text_area("Running tasks", output, disabled=True)

    output = ""
    for i, id in enumerate(q.started_job_registry.get_queue().job_ids):
        job = Job.fetch(id=id, connection=Redis())

        # Regular expression to extract the value of run_name
        match = re.search(r"run_name='([^']*)'", job.description)
        if match:
            output = output + "Task " + str(i)  + "\t"
            run_name = match.group(1)
            output = output + run_name + "\t"
            output = output + "Enqueued at " + str(job.enqueued_at) + "\n" 

    st.text_area("Queued tasks", output, disabled=True)

@st.fragment
def model_training():
    if 'training_set' not in st.session_state:
        st.session_state['training_set'] = []

    m_lists = next(os.walk(os.path.join("datasets", "training")), (None, None, []))[1]
    m_lists = natsorted(m_lists)

    # Choose the design to train the model
    design = st.selectbox(
        "Choose the design for training",
        m_lists,
    )

    col1, col2, _ = st.columns([3, 3, 15])

    with col1:
        if st.button("Add", type="secondary", disabled=1 if design is None or design in st.session_state['training_set'] else 0):
            print(design)
            st.session_state['training_set'].append(design)
    with col2:
        if design in st.session_state['training_set']:
            if st.button("Remove", type="primary"):
                st.session_state['training_set'].pop(st.session_state['training_set'].index(design))

    st.caption("Training Set:")
    if len(st.session_state['training_set']) == 0:
        st.caption("No dataset selected.")

    for train_set in st.session_state['training_set']:
        st.caption(f"{train_set}")

    # Choose the number of epochs and learning rate
    epoch = st.slider("Choose number of epoches", 0, 100, 10)
    p_lr = st.number_input("Initial learning rate", 0.0001, format="%.4f", step=1e-4)

    # Choose the name of the experiment
    exp_name = st.text_input("Name of the experiment ", placeholder="Please use A-Z a-z and '-' for the experiment name", value="", max_chars=50)

    if exp_name != "":
        if os.path.exists(f"mlflow/{exp_name}"):
            st.text(f"The experiment {exp_name} already exists")
        if not is_valid_string(exp_name):
            st.text(f"Please only use A-Z a-z and '-' for the experiment name")

    col1, col2, _ = st.columns([3, 3, 12])
    if col1.button("Submit", type="secondary", disabled=1 if exp_name == "" or os.path.exists(f"mlflow/{exp_name}") or not is_valid_string(exp_name) or len(st.session_state['training_set']) == 0 else 0):
        if not os.path.exists(f"mlflow/{exp_name}"):
            with st.spinner("Running:"):
                os.makedirs(f"mlflow/{exp_name}/datasets", exist_ok=True)
                for train_set in st.session_state['training_set']:
                    shutil.copytree(f"datasets/training/{train_set}", f"mlflow/{exp_name}/datasets/training/{train_set}")

                shutil.copytree(f"datasets/testing", f"mlflow/{exp_name}/datasets/testing")
                shutil.copytree(f"congestion", f"mlflow/{exp_name}/congestion")
                shutil.copytree(f"utils", f"mlflow/{exp_name}/utils")

                shutil.copyfile("train.py", f"mlflow/{exp_name}/train.py")
                shutil.copyfile("job.py", f"mlflow/{exp_name}/job.py")
                shutil.copyfile("python_env.yaml", f"mlflow/{exp_name}/python_env.yaml")
                shutil.copyfile("MLProject", f"mlflow/{exp_name}/MLproject")

                q = Queue(connection=Redis())
                q.enqueue(submit_mlflow, 
                            args=(os.path.join(os.getcwd(), "mlflow", exp_name),),
                            kwargs={
                                "epochs": str(epoch),
                                "lr": str(p_lr),
                                "batch_size": "4",
                                "run_name": exp_name
                            },
                            job_timeout=3600)
                st.caption("Job Submitted")

    col2.link_button("Monitor", "http://localhost:3333/", type="primary")

if __name__ == "__main__":
    # ML Model Training 
    st.subheader("ML Training", divider=True)

    designs_dir = Path("designs")
    design_files = [f.name for f in designs_dir.iterdir() if f.is_dir()]

    model_training()
    monitor_jobs()