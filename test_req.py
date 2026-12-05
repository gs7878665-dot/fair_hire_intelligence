import requests

url = "http://127.0.0.1:5000/audit"
payload = {
    'sensitive_col': 'experience',
    'outcome_col': 'salary_prediction'
}
files = [
    ('file', ('sample.csv', open('sample.csv', 'rb'), 'text/csv'))
]

response = requests.post(url, data=payload, files=files)
print(f"Status: {response.status_code}")
print(f"Headers: {response.headers}")
print(f"Body: {response.text}")
