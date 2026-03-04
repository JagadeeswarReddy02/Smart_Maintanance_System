

# models.py
class Technician:
    def __init__(self, name, skills, location, experience=0):
        self.name = name
        self.skills = skills
        self.location = location
        self.experience = int(experience or 0)

class Job:
    def __init__(self, job_id, required_skill, location, complexity=3):
        self.job_id = job_id
        self.required_skill = required_skill
        self.location = location
        self.complexity = int(complexity or 3)
