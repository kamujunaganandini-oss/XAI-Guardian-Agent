import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

rows = 10000

start_date = datetime(2026,1,1)

departments = {
    "Trading":["bets_transactions"],
    "Risk":["risk_scores","fraud_signals"],
    "Marketing":["marketing_segments","customer_profiles"],
    "Data Science":["analytics_features","model_training_data"],
    "Engineering":["etl_logs","pipeline_metadata"],
    "Compliance":["audit_logs","customer_profiles"]
}

systems = [
"Betting Platform",
"Payments System",
"Customer DB",
"Analytics Warehouse",
"Fraud Detection",
"Data Pipeline"
]

roles = ["Analyst","Engineer","Admin","Data Scientist","Manager"]

regions = ["UK","Italy","Spain","India","US"]

insider_group = ["E7771","E7772","E7773"]

data = []

for i in range(rows):

    # base timestamp
    timestamp = start_date + timedelta(minutes=random.randint(0,60*24*60))

    dept = random.choice(list(departments.keys()))
    dataset = random.choice(departments[dept])
    role = random.choice(roles)
    region = random.choice(regions)
    system = random.choice(systems)

    access_type = random.choice(["read","write","export"])

    sensitivity = random.choices(
        ["public","internal","confidential","pii"],
        weights=[0.2,0.4,0.25,0.15]
    )[0]

    employee_id = f"E{random.randint(1000,9999)}"

    # insider threat pattern
    if random.random() < 0.01:
        employee_id = random.choice(insider_group)

    # base activity
    records_accessed = np.random.poisson(500)
    query_volume = np.random.poisson(25)

    # working hours
    hour = timestamp.hour

    unusual_access = 1 if hour < 6 or hour > 22 else 0

    privilege_escalation = 1 if random.random() < 0.03 else 0

    export_size = max(0,np.random.normal(15,10))

    ip_risk = round(random.uniform(0.1,0.9),2)

    violation = "no"
    violation_type = "none"

    # coordinated insider pattern
    if employee_id in insider_group:

        query_volume += random.randint(100,300)
        export_size += random.randint(50,120)
        ip_risk = round(random.uniform(0.8,0.98),2)

        violation = "yes"
        violation_type = "coordinated_data_exfiltration"

    # other anomalies
    elif (
        query_volume > 120
        or export_size > 80
        or privilege_escalation == 1
        or unusual_access == 1
        or ip_risk > 0.9
    ):
        violation = "yes"
        violation_type = random.choice([
            "excessive_query_volume",
            "pii_export",
            "privilege_escalation_attempt",
            "off_hours_access",
            "suspicious_ip_access"
        ])

    governance_score = round(random.uniform(0.75,0.98),2)

    if violation == "yes":
        governance_score = round(random.uniform(0.2,0.6),2)

    data.append([
        timestamp,
        employee_id,
        dept,
        role,
        region,
        system,
        dataset,
        access_type,
        sensitivity,
        violation,
        violation_type,
        records_accessed,
        query_volume,
        unusual_access,
        privilege_escalation,
        round(export_size,2),
        ip_risk,
        governance_score
    ])

columns = [
"timestamp",
"employee_id",
"department",
"role",
"region",
"system_accessed",
"dataset_accessed",
"access_type",
"sensitivity_level",
"policy_violation",
"violation_type",
"records_accessed",
"query_volume_last_hour",
"unusual_access_time",
"privilege_escalation",
"data_exported_mb",
"login_ip_risk_score",
"governance_score"
]

df = pd.DataFrame(data,columns=columns)

df.to_csv("enterprise_data_governance_activity.csv",index=False)

print("Dataset generated: enterprise_data_governance_activity.csv")