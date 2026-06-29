import re
from datetime import datetime

# Reference date for chronological calculations (hackathon date context is June 2026)
REFERENCE_DATE = datetime(2026, 6, 25)

# Patterns to extract founding year from job description
FOUNDED_PATTERNS = [
    re.compile(r"\bfounded\s+in\s+(\d{4})\b", re.IGNORECASE),
    re.compile(r"\bestablished\s+in\s+(\d{4})\b", re.IGNORECASE),
    re.compile(r"\bincorporated\s+in\s+(\d{4})\b", re.IGNORECASE),
    re.compile(r"\blaunched\s+in\s+(\d{4})\b", re.IGNORECASE),
    re.compile(r"\bstartup\s+founded\s+(\d{4})\b", re.IGNORECASE),
    # "founded X years ago" -> relative to 2026
    re.compile(r"\bfounded\s+(\d+)\s+years\s+ago\b", re.IGNORECASE),
    re.compile(r"\bstarted\s+(\d+)\s+years\s+ago\b", re.IGNORECASE),
]

def is_honeypot(candidate) -> tuple[bool, str]:
    """
    Checks if a candidate is a honeypot (has a subtly impossible profile).
    Returns (True, reason) if it's a honeypot, else (False, "").
    """
    cid = candidate.get("candidate_id", "UNKNOWN")
    
    # 1. Zero-Duration Experts/Advanced Skills
    # Trap: "expert" proficiency in 10 skills with 0 years (0 months) used.
    # If any skill is listed as 'expert' but has 0 duration_months, it's a honeypot.
    skills = candidate.get("skills", [])
    expert_zero_months = []
    for s in skills:
        name = s.get("name", "")
        prof = s.get("proficiency", "").lower()
        dur = s.get("duration_months", 0)
        if prof == "expert" and dur == 0:
            expert_zero_months.append(name)
            
    if len(expert_zero_months) >= 1:
        return True, f"Candidate {cid}: Zero-duration expert skill(s): {expert_zero_months}"

    # 2. Chronological Job Timeline & Duration Discrepancies
    career_history = candidate.get("career_history", [])
    for idx, job in enumerate(career_history):
        title = job.get("title", "")
        company = job.get("company", "")
        start_str = job.get("start_date")
        end_str = job.get("end_date")
        dur_months = job.get("duration_months", 0)
        desc = job.get("description", "")
        
        if not start_str:
            continue
            
        try:
            start_date = datetime.strptime(start_str, "%Y-%m-%d")
        except ValueError:
            return True, f"Candidate {cid}: Invalid start_date format: {start_str} in job {title}"
            
        if end_str:
            try:
                end_date = datetime.strptime(end_str, "%Y-%m-%d")
            except ValueError:
                return True, f"Candidate {cid}: Invalid end_date format: {end_str} in job {title}"
        else:
            end_date = REFERENCE_DATE
            
        # Job timeline validity
        if start_date > end_date:
            return True, f"Candidate {cid}: Job start_date {start_str} is after end_date {end_str or 'present'} in job {title}"
            
        if start_date > REFERENCE_DATE:
            return True, f"Candidate {cid}: Job start_date {start_str} is in the future relative to {REFERENCE_DATE.strftime('%Y-%m-%d')}"
            
        # Chronological months difference calculation
        # Adding 1 to allow for partial months/inclusive bounds
        chron_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month) + 1
        
        # If job claims duration_months significantly longer than chronological time elapsed
        if dur_months > chron_months + 1:
            return True, f"Candidate {cid}: Impossible duration: job {title} at {company} claims {dur_months} months but chronological period is {chron_months} months"

        # 3. Company Founding Date Contradictions
        # E.g., 8 years of experience at a company founded 3 years ago
        for pattern in FOUNDED_PATTERNS:
            match = pattern.search(desc)
            if match:
                val = int(match.group(1))
                # Check if it was matching "X years ago" or a calendar year
                if val < 100:  # "X years ago"
                    founding_year = REFERENCE_DATE.year - val
                else:  # calendar year
                    founding_year = val
                    
                # If candidate worked there before the founding year
                if start_date.year < founding_year:
                    return True, f"Candidate {cid}: Worked at {company} in {start_date.year} but company description says it was founded in {founding_year}"
                
                # If job duration exceeds the company's age since founding
                company_age_years = REFERENCE_DATE.year - founding_year
                job_duration_years = dur_months / 12.0
                if job_duration_years > company_age_years + 0.5:
                    return True, f"Candidate {cid}: Job duration ({job_duration_years:.1f} yrs) exceeds company age since founding ({company_age_years} yrs in {founding_year}) at {company}"

    # 4. Education Timeline Anomalies
    education = candidate.get("education", [])
    for edu in education:
        start_yr = edu.get("start_year")
        end_yr = edu.get("end_year")
        inst = edu.get("institution", "")
        
        if start_yr and end_yr:
            if start_yr > end_yr:
                return True, f"Candidate {cid}: Education start year {start_yr} is after end year {end_yr} at {inst}"
            
            if start_yr > REFERENCE_DATE.year:
                return True, f"Candidate {cid}: Education start year {start_yr} is in the future at {inst}"

    # 5. Experience Years Contradiction
    # Total experience years listed in profile cannot be larger than the span of time since their earliest career job start date
    if career_history:
        earliest_start = None
        for job in career_history:
            start_str = job.get("start_date")
            if start_str:
                try:
                    start_date = datetime.strptime(start_str, "%Y-%m-%d")
                    if earliest_start is None or start_date < earliest_start:
                        earliest_start = start_date
                except ValueError:
                    pass
                    
        if earliest_start:
            max_possible_exp_years = (REFERENCE_DATE - earliest_start).days / 365.25
            profile_exp = candidate.get("profile", {}).get("years_of_experience", 0.0)
            if profile_exp > max_possible_exp_years + 1.0:
                return True, f"Candidate {cid}: Profile claims {profile_exp} years of experience, but earliest career start date {earliest_start.strftime('%Y-%m-%d')} only allows for max {max_possible_exp_years:.1f} years"

    return False, ""
