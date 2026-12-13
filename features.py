"""Feature rules shared by training (Fastapi_ml_models.py) and the API (App.py)."""

TIER_1_CITIES = {'mumbai', 'delhi', 'bangalore', 'chennai', 'kolkata', 'hyderabad', 'pune'}
TIER_2_CITIES = {
    'jaipur', 'chandigarh', 'indore', 'lucknow', 'ranchi', 'patna', 'visakhapatnam', 'coimbatore',
    'bhopal', 'nagpur', 'vadodara', 'surat', 'rajkot', 'jodhpur', 'raipur', 'amritsar', 'varanasi',
    'agra', 'dehradun', 'mysore', 'jabalpur', 'guwahati', 'thiruvananthapuram', 'ludhiana', 'nashik',
    'allahabad', 'udaipur', 'aurangabad', 'hubli', 'belgaum', 'salem', 'vijayawada', 'tiruchirappalli',
    'bhavnagar', 'gwalior', 'dhanbad', 'bareilly', 'aligarh', 'gaya', 'kozhikode', 'warangal',
    'kolhapur', 'bilaspur', 'jalandhar', 'noida', 'guntur', 'asansol', 'siliguri',
}
# Other spellings of the same city
CITY_ALIASES = {
    'bengaluru': 'bangalore', 'bombay': 'mumbai', 'calcutta': 'kolkata', 'madras': 'chennai',
    'new delhi': 'delhi', 'vishakhapatnam': 'visakhapatnam', 'vijaywada': 'vijayawada',
    'mysuru': 'mysore', 'prayagraj': 'allahabad',
}


def bmi(weight, height):
    return weight / (height ** 2)


def age_group(age):
    if age < 25:
        return 'young'
    if age < 45:
        return 'adult'
    if age < 60:
        return 'middle_aged'
    return 'senior'


def lifestyle_risk(smoker, bmi_value):
    if smoker and bmi_value > 30:
        return 'high'
    if smoker and bmi_value > 27:
        return 'medium'
    return 'low'


def city_tier(city):
    name = ' '.join(city.split()).lower()
    name = CITY_ALIASES.get(name, name)
    if name in TIER_1_CITIES:
        return 1
    if name in TIER_2_CITIES:
        return 2
    return 3
