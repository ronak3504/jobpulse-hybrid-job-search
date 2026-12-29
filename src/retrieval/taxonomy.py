"""Controlled vocabulary shared by the posting generator and the stub agent's parser.

Each role family has title variants, everyday aliases, skills and responsibility
sentences. The aliases are deliberately absent from generated postings, except
where a title happens to contain one.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RoleFamily:
    key: str
    titles: tuple[str, ...]
    aliases: tuple[str, ...]
    skills: tuple[str, ...]
    duties: tuple[str, ...]
    base_salary: int  # mid-level annual USD


def _f(key, base, titles, aliases, skills, duties) -> RoleFamily:
    return RoleFamily(key, tuple(titles), tuple(aliases), tuple(skills), tuple(duties), base)


ROLE_FAMILIES: tuple[RoleFamily, ...] = (
    _f("backend", 120_000,
       ["Backend Engineer", "Backend Developer", "Server-Side Software Engineer"],
       ["back-end engineer", "back end developer", "api developer", "backend"],
       ["Python", "Java", "Go", "PostgreSQL", "Redis", "REST APIs", "gRPC", "Kafka",
        "Docker", "FastAPI", "Spring Boot"],
       ["Design and operate REST services that handle millions of requests a day",
        "Model relational schemas and tune slow database queries",
        "Break a monolith into well-tested microservices",
        "Own payment and ledger services end to end"]),
    _f("frontend", 112_000,
       ["Frontend Engineer", "Frontend Developer", "UI Engineer"],
       ["front-end engineer", "front end developer", "web ui developer", "frontend"],
       ["JavaScript", "TypeScript", "React", "Vue", "CSS", "HTML", "Next.js", "Webpack", "Accessibility"],
       ["Build responsive, accessible interfaces used by customers in the browser",
        "Maintain a shared component library and design tokens",
        "Improve page load speed and Core Web Vitals",
        "Turn Figma mockups into polished interactive pages"]),
    _f("fullstack", 118_000,
       ["Full Stack Engineer", "Full Stack Developer", "Product Engineer"],
       ["full-stack engineer", "fullstack developer", "fullstack"],
       ["TypeScript", "React", "Node.js", "Python", "PostgreSQL", "GraphQL", "Docker", "AWS"],
       ["Ship features across the browser, the API and the database",
        "Work directly with customers to prototype and iterate quickly",
        "Own internal tools from schema to user interface"]),
    _f("mobile_android", 114_000,
       ["Android Engineer", "Android Developer"],
       ["android app developer", "android"],
       ["Kotlin", "Java", "Jetpack Compose", "Android SDK", "Gradle", "Firebase"],
       ["Build and release our Google Play application",
        "Reduce crash rates and battery drain on low-end handsets",
        "Implement offline sync for users with patchy connectivity"]),
    _f("mobile_ios", 118_000,
       ["iOS Engineer", "iOS Developer"],
       ["iphone developer", "iphone app developer", "ios"],
       ["Swift", "SwiftUI", "Objective-C", "Xcode", "Core Data", "Combine"],
       ["Craft fluid App Store experiences for iPhone and iPad",
        "Adopt new Apple platform features on launch day",
        "Profile memory and rendering performance on device"]),
    _f("ml_engineer", 145_000,
       ["Machine Learning Engineer", "ML Engineer", "Applied Machine Learning Engineer"],
       ["machine learning", "ml", "ai engineer"],
       ["Python", "PyTorch", "TensorFlow", "scikit-learn", "MLflow", "Kubernetes", "Feature Stores", "Spark"],
       ["Train and deploy recommendation and ranking models to production",
        "Build pipelines that retrain and monitor models for drift",
        "Serve low-latency predictions behind online experiments",
        "Develop models that flag fraudulent transactions"]),
    _f("nlp_engineer", 150_000,
       ["NLP Engineer", "Large Language Model Engineer", "Conversational AI Engineer"],
       ["natural language processing engineer", "llm engineer", "nlp"],
       ["Python", "Transformers", "PyTorch", "LangChain", "Vector Databases", "Prompt Engineering", "spaCy"],
       ["Fine-tune language models for document understanding",
        "Build retrieval-augmented question answering over internal documents",
        "Evaluate chatbot answers for accuracy and safety"]),
    _f("cv_engineer", 146_000,
       ["Computer Vision Engineer", "Perception Engineer"],
       ["image recognition engineer", "computer vision"],
       ["Python", "C++", "OpenCV", "PyTorch", "CUDA", "ONNX", "Object Detection"],
       ["Detect defects from camera feeds on the factory floor",
        "Fuse lidar and camera data for autonomous vehicles",
        "Optimise image segmentation networks for edge devices"]),
    _f("data_scientist", 130_000,
       ["Data Scientist", "Applied Scientist", "Decision Scientist"],
       ["data science", "statistician"],
       ["Python", "R", "SQL", "Statistics", "Causal Inference", "A/B Testing", "scikit-learn", "Pandas"],
       ["Design experiments and quantify the effect of product changes",
        "Forecast demand and explain the uncertainty to stakeholders",
        "Build churn and lifetime-value models"]),
    _f("data_engineer", 128_000,
       ["Data Engineer", "Analytics Engineer", "Data Platform Engineer"],
       ["etl developer", "data engineering", "data pipeline engineer"],
       ["Python", "SQL", "Spark", "Airflow", "dbt", "Snowflake", "Kafka", "BigQuery"],
       ["Build batch and streaming pipelines feeding the warehouse",
        "Model clean, documented tables that analysts trust",
        "Cut warehouse spend by redesigning partitions and jobs"]),
    _f("data_analyst", 82_000,
       ["Data Analyst", "Business Intelligence Analyst", "Product Analyst"],
       ["bi analyst", "reporting analyst", "data analytics"],
       ["SQL", "Tableau", "Excel", "Power BI", "Python", "Looker"],
       ["Create dashboards that track weekly business performance",
        "Answer ad hoc questions from sales and marketing with data",
        "Define metrics and keep reporting consistent across teams"]),
    _f("devops", 126_000,
       ["DevOps Engineer", "Platform Engineer", "Infrastructure Engineer"],
       ["dev ops engineer", "cloud infrastructure engineer", "devops"],
       ["Kubernetes", "Terraform", "AWS", "Docker", "CI/CD", "Linux", "Ansible", "Jenkins"],
       ["Automate cloud provisioning with infrastructure as code",
        "Run the build and release pipelines used by every team",
        "Migrate workloads from virtual machines to containers"]),
    _f("sre", 138_000,
       ["Site Reliability Engineer", "Production Engineer"],
       ["sre", "reliability engineer"],
       ["Kubernetes", "Prometheus", "Grafana", "Go", "Linux", "Incident Response", "Terraform"],
       ["Define service level objectives and manage error budgets",
        "Join the on-call rotation and lead blameless postmortems",
        "Eliminate toil by automating operational work"]),
    _f("security", 134_000,
       ["Security Engineer", "Application Security Engineer", "Information Security Analyst"],
       ["cybersecurity engineer", "cyber security analyst", "infosec", "cybersecurity"],
       ["Penetration Testing", "SIEM", "Threat Modeling", "OWASP", "IAM", "Python", "Cryptography"],
       ["Hunt for vulnerabilities in our products before attackers do",
        "Monitor alerts and respond to intrusions",
        "Review architecture for weaknesses and advise developers on fixes"]),
    _f("qa", 88_000,
       ["QA Engineer", "Software Development Engineer in Test", "Test Automation Engineer"],
       ["quality assurance engineer", "sdet", "software tester"],
       ["Selenium", "Cypress", "Playwright", "Java", "Python", "Test Planning", "JUnit"],
       ["Automate regression suites that run on every commit",
        "Find edge cases before customers do",
        "Own release sign-off and defect triage"]),
    _f("embedded", 116_000,
       ["Embedded Software Engineer", "Firmware Engineer"],
       ["embedded systems engineer", "embedded developer"],
       ["C", "C++", "RTOS", "ARM", "I2C", "Embedded Linux", "Rust"],
       ["Write low-level code for battery-powered sensors",
        "Bring up new circuit boards and debug with an oscilloscope",
        "Implement over-the-air update mechanisms for connected devices"]),
    _f("game", 104_000,
       ["Game Developer", "Gameplay Programmer"],
       ["video game programmer", "game programmer"],
       ["Unity", "C#", "Unreal Engine", "C++", "3D Math", "Shaders"],
       ["Prototype combat and movement mechanics with designers",
        "Optimise frame rate on consoles and mobile",
        "Build multiplayer matchmaking and netcode"]),
    _f("blockchain", 140_000,
       ["Blockchain Engineer", "Smart Contract Developer"],
       ["web3 developer", "crypto developer"],
       ["Solidity", "Ethereum", "Rust", "Hardhat", "Cryptography", "TypeScript"],
       ["Write and audit on-chain lending protocols",
        "Integrate wallets and decentralised exchanges"]),
    _f("product_manager", 135_000,
       ["Product Manager", "Technical Product Manager"],
       ["product owner", "product management"],
       ["Roadmapping", "User Research", "SQL", "Agile", "A/B Testing", "Stakeholder Management"],
       ["Decide what we build next and explain why",
        "Interview customers and turn findings into a roadmap",
        "Coordinate launches across engineering, design and sales"]),
    _f("ux_designer", 105_000,
       ["Product Designer", "UX Designer", "UX Researcher"],
       ["user experience designer", "ui/ux designer", "ux"],
       ["Figma", "Prototyping", "User Research", "Design Systems", "Wireframing", "Accessibility"],
       ["Run usability studies and translate insights into flows",
        "Sketch, prototype and refine end-to-end journeys",
        "Evolve our visual language across web and mobile"]),
    _f("project_manager", 98_000,
       ["Project Manager", "Program Manager", "Scrum Master"],
       ["delivery manager", "agile coach"],
       ["Agile", "Jira", "Risk Management", "Stakeholder Management", "Budgeting", "Scrum"],
       ["Keep cross-functional programmes on schedule and within budget",
        "Facilitate sprint ceremonies and remove blockers"]),
    _f("marketing", 78_000,
       ["Digital Marketing Specialist", "Growth Marketing Manager", "SEO Specialist"],
       ["online marketer", "digital marketing"],
       ["SEO", "Google Analytics", "Content Strategy", "Paid Search", "Email Marketing", "Copywriting"],
       ["Grow organic traffic and optimise landing pages",
        "Plan paid campaigns and report on acquisition cost",
        "Write newsletters that customers actually open"]),
    _f("sales", 92_000,
       ["Account Executive", "Sales Development Representative", "Sales Engineer"],
       ["salesperson", "sales rep"],
       ["Salesforce", "Negotiation", "Prospecting", "CRM", "Solution Selling", "Presentations"],
       ["Close new business with mid-market companies",
        "Demo the platform to technical buyers",
        "Build a pipeline through outbound calls and email"]),
    _f("support", 62_000,
       ["Customer Support Specialist", "Technical Support Engineer", "Customer Success Manager"],
       ["help desk", "customer service"],
       ["Zendesk", "Troubleshooting", "CRM", "SQL", "Onboarding", "Communication"],
       ["Resolve customer tickets with empathy and accuracy",
        "Guide new clients through onboarding and training",
        "Escalate and reproduce bugs for engineering"]),
)

FAMILY_BY_KEY = {f.key: f for f in ROLE_FAMILIES}

# (city, country, salary multiplier)
LOCATIONS: tuple[tuple[str, str, float], ...] = (
    ("San Francisco", "USA", 1.35), ("New York", "USA", 1.28), ("Seattle", "USA", 1.25),
    ("Austin", "USA", 1.08), ("Boston", "USA", 1.15), ("Chicago", "USA", 1.04),
    ("Toronto", "Canada", 0.88), ("Vancouver", "Canada", 0.86),
    ("London", "UK", 0.95), ("Edinburgh", "UK", 0.78), ("Berlin", "Germany", 0.82),
    ("Munich", "Germany", 0.88), ("Amsterdam", "Netherlands", 0.86), ("Dublin", "Ireland", 0.88),
    ("Paris", "France", 0.76), ("Bengaluru", "India", 0.38), ("Hyderabad", "India", 0.35),
    ("Pune", "India", 0.32), ("Mumbai", "India", 0.36), ("Singapore", "Singapore", 0.90),
    ("Sydney", "Australia", 0.92), ("Tokyo", "Japan", 0.74),
)

LOCATION_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru", "nyc": "New York", "new york city": "New York",
    "sf": "San Francisco", "bay area": "San Francisco", "bombay": "Mumbai",
    "united states": "USA", "u.s.": "USA", "united kingdom": "UK", "england": "UK",
    "holland": "Netherlands",
}

SKILL_ALIASES: dict[str, str] = {
    "k8s": "Kubernetes", "postgres": "PostgreSQL", "js": "JavaScript", "ts": "TypeScript",
    "golang": "Go", "reactjs": "React", "react.js": "React", "nodejs": "Node.js",
    "sklearn": "scikit-learn", "amazon web services": "AWS", "ab testing": "A/B Testing",
    "tf": "TensorFlow", "vuejs": "Vue", "csharp": "C#", "cpp": "C++",
}

ALL_SKILLS: tuple[str, ...] = tuple(sorted({s for f in ROLE_FAMILIES for s in f.skills}))
ALL_PLACES: tuple[str, ...] = tuple(
    dict.fromkeys([c for c, _, _ in LOCATIONS] + [c for _, c, _ in LOCATIONS])
)


def canonical_location(value: str) -> str:
    cleaned = " ".join(value.split()).strip(" ,.")
    alias = LOCATION_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    return next((p for p in ALL_PLACES if p.lower() == cleaned.lower()), cleaned)


def canonical_skill(value: str) -> str:
    cleaned = " ".join(value.split())
    alias = SKILL_ALIASES.get(cleaned.lower())
    if alias:
        return alias
    return next((s for s in ALL_SKILLS if s.lower() == cleaned.lower()), cleaned)
