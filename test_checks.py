import requests
import time
import json
import uuid

BASE_URL = 'http://127.0.0.1:8000'

def p(msg): print(msg)

p('--- CHECK 16: Long password signup ---')
username = f'testuser_{uuid.uuid4().hex[:8]}'
long_pw = 'a' * 150
res = requests.post(f'{BASE_URL}/signup', json={'username': username, 'password': long_pw})
p(f'Signup status: {res.status_code}, body: {res.text}')

p('\n--- CHECK 1: Login works ---')
res = requests.post(f'{BASE_URL}/login', data={'username': username, 'password': long_pw})
has_token = 'access_token' in res.json()
p(f'Login status: {res.status_code}, Has token: {has_token}')
token = res.json().get('access_token', '')
headers = {'Authorization': f'Bearer {token}'}

p('\n--- CHECK 17: Negative numeric validation ---')
bad_data = {
    'network_bytes': 100,
    'connection_duration_sec': 10,
    'failed_login_count': -5,
    'unique_ports_contacted': 1,
    'outbound_connections': 1,
    'unusual_login_hour': 0,
    'payload_size_kb': 1,
    'reputation_score': 100,
    'previous_incidents': 0,
    'connection_frequency': 1,
    'protocol_type': 'TCP',
    'is_foreign_location': 0
}
res = requests.post(f'{BASE_URL}/predict', json=bad_data, headers=headers)
p(f'Bad data status: {res.status_code}')
p(f'Bad data response: {json.dumps(res.json(), indent=2)}')

p('\n--- CHECK 2: Submit low-risk case (AUTO_CLEAR) ---')
low_risk = {
    'network_bytes': 500,
    'connection_duration_sec': 10,
    'failed_login_count': 0,
    'unique_ports_contacted': 1,
    'outbound_connections': 1,
    'unusual_login_hour': 0,
    'payload_size_kb': 0.5,
    'reputation_score': 95,
    'previous_incidents': 0,
    'connection_frequency': 0.1,
    'protocol_type': 'TCP',
    'is_foreign_location': 0
}
res = requests.post(f'{BASE_URL}/predict', json=low_risk, headers=headers)
p(f'Low risk status: {res.status_code}')
clear_case = res.json()
p(f'Routing: {clear_case.get("routing_decision")}')
p(f'LLM Explanation generated? {bool(clear_case.get("explanation") and not clear_case.get("explanation").startswith("Error"))}')

p('\n--- CHECK 3: Submit high-risk case (AUTO_ESCALATE) ---')
high_risk = {
    'network_bytes': 9999999,
    'connection_duration_sec': 3600,
    'failed_login_count': 50,
    'unique_ports_contacted': 100,
    'outbound_connections': 500,
    'unusual_login_hour': 1,
    'payload_size_kb': 50000,
    'reputation_score': 5,
    'previous_incidents': 10,
    'connection_frequency': 100.0,
    'protocol_type': 'UDP',
    'is_foreign_location': 1
}
res = requests.post(f'{BASE_URL}/predict', json=high_risk, headers=headers)
p(f'High risk status: {res.status_code}')
esc_case = res.json()
p(f'Routing: {esc_case.get("routing_decision")}')
p(f'LLM Explanation generated? {bool(esc_case.get("explanation") and not esc_case.get("explanation").startswith("Error"))}')

p('\n--- CHECK 4: Submit mixed case (HUMAN_REVIEW) ---')
mixed = {
    'network_bytes': 15000,
    'connection_duration_sec': 30,
    'failed_login_count': 2,
    'unique_ports_contacted': 5,
    'outbound_connections': 3,
    'unusual_login_hour': 1,
    'payload_size_kb': 15,
    'reputation_score': 65,
    'previous_incidents': 1,
    'connection_frequency': 5,
    'protocol_type': 'TCP',
    'is_foreign_location': 0
}
res = requests.post(f'{BASE_URL}/predict', json=mixed, headers=headers)
rev_case = res.json()
p(f'Mixed risk routing: {rev_case.get("routing_decision")}')
p(f'Prob: {rev_case.get("attack_probability")}')
p(f'LLM Explanation generated? {bool(rev_case.get("explanation") and not rev_case.get("explanation").startswith("Error"))}')

p('\n--- CHECK 6: Review Queue ---')
res = requests.get(f'{BASE_URL}/review-queue', headers=headers)
queue = res.json()
p(f'Queue length: {len(queue)}')
if queue:
    c = queue[0]
    p(f'Has input_data? {bool(c.get("input_data"))}')
    p(f'Has similar_cases? {bool(c.get("similar_cases"))}')
    p(f'Has explanation? {bool(c.get("explanation"))}')

p('\n--- CHECK 7: Confirm on review case updates dashboard ---')
if queue:
    c_id = queue[0]['case_id']
    res = requests.post(f'{BASE_URL}/human-decision', json={'case_id': c_id, 'human_decision': 'Attack'}, headers=headers)
    p(f'Submit decision status: {res.status_code}')
    metrics = requests.get(f'{BASE_URL}/metrics', headers=headers).json()
    p(f'AI-Human Agreement Rate after decision: {metrics.get("ai_human_agreement_rate")}')

p('\n--- CHECK 11: Delete a case ---')
res = requests.delete(f'{BASE_URL}/case/{clear_case.get("case_id")}', headers=headers)
p(f'Delete status: {res.status_code}')
