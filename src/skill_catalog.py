"""Hand-written metadata for every technical skill of the job dataset.

For each skill: a category, an *indicative* learning stage, a one-line
description and, when one exists, the official website of the tool.
Conceptual skills (e.g. RAG, System Design) have no single official site, so
no link is given rather than an arbitrary one.

Stages are a rough guide for ordering a learning plan, not an assessment:
  Foundation   - usually learned first; needed by many other skills.
  Intermediate - builds on the foundations; tool- or framework-specific.
  Advanced     - production / architecture topics or fast-moving tooling.
"""

from dataclasses import dataclass

STAGES: tuple[str, ...] = ("Foundation", "Intermediate", "Advanced")

PROGRAMMING = "Programming languages"
ML_DS = "Machine learning & data science"
LLM = "LLM & generative AI"
CLOUD = "Cloud & MLOps"
SOFTWARE = "Software engineering"
DATA_BI = "Data & BI tools"
OTHER = "Other"

CATEGORIES: tuple[str, ...] = (PROGRAMMING, ML_DS, LLM, CLOUD, SOFTWARE, DATA_BI, OTHER)


@dataclass(frozen=True)
class SkillInfo:
    category: str
    stage: str
    description: str
    url: str | None = None


F, I, A = STAGES

SKILL_CATALOG: dict[str, SkillInfo] = {
    # ---- Programming languages ----
    "Python": SkillInfo(PROGRAMMING, F, "Main language of AI/ML work.", "https://www.python.org"),
    "SQL": SkillInfo(PROGRAMMING, F, "Querying relational databases.", None),
    "Java": SkillInfo(PROGRAMMING, F, "General-purpose language common in enterprise back-ends.", "https://dev.java"),
    "Javascript": SkillInfo(PROGRAMMING, F, "Language of the web front-end (and Node.js back-ends).",
                            "https://developer.mozilla.org/docs/Web/JavaScript"),
    "C": SkillInfo(PROGRAMMING, F, "Low-level systems language.", None),
    "C++": SkillInfo(PROGRAMMING, I, "Performance-critical code, inference engines.", "https://isocpp.org"),
    "C#": SkillInfo(PROGRAMMING, F, "Main language of the .NET platform.", "https://learn.microsoft.com/dotnet/csharp/"),
    "R": SkillInfo(PROGRAMMING, F, "Statistics-oriented language.", "https://www.r-project.org"),

    # ---- Machine learning & data science ----
    "ML": SkillInfo(ML_DS, F, "Supervised / unsupervised learning fundamentals.", None),
    "Scikit-learn": SkillInfo(ML_DS, F, "Classic ML library for Python.", "https://scikit-learn.org"),
    "NumPy": SkillInfo(ML_DS, F, "Numerical arrays for Python.", "https://numpy.org"),
    "Pandas": SkillInfo(ML_DS, F, "Tabular data manipulation in Python.", "https://pandas.pydata.org"),
    "Data Cleaning": SkillInfo(ML_DS, F, "Handling missing, inconsistent and noisy data.", None),
    "TensorFlow/PyTorch": SkillInfo(ML_DS, I, "Deep learning frameworks (either one is accepted).", "https://pytorch.org"),
    "TensorFlow": SkillInfo(ML_DS, I, "Deep learning framework by Google.", "https://www.tensorflow.org"),
    "PyTorch": SkillInfo(ML_DS, I, "Deep learning framework by Meta.", "https://pytorch.org"),
    "NLP": SkillInfo(ML_DS, I, "Natural language processing techniques.", None),
    "Hugging Face": SkillInfo(ML_DS, I, "Hub and libraries for pretrained models.", "https://huggingface.co"),
    "Feature Engineering": SkillInfo(ML_DS, I, "Building informative model inputs.", None),
    "Model Training": SkillInfo(ML_DS, I, "Training and tuning models.", None),
    "Model Evaluation": SkillInfo(ML_DS, I, "Metrics, validation and error analysis.", None),

    # ---- LLM & generative AI ----
    "LLMs": SkillInfo(LLM, F, "Using large language models in applications.", None),
    "GenAI": SkillInfo(LLM, F, "Generative AI concepts and use cases.", None),
    "Prompt Engineering": SkillInfo(LLM, F, "Designing effective prompts for LLMs.", None),
    "OpenAI": SkillInfo(LLM, F, "OpenAI models and API.", "https://platform.openai.com/docs"),
    "Anthropic": SkillInfo(LLM, F, "Anthropic (Claude) models and API.", "https://www.anthropic.com"),
    "Anthropic/OpenAI SDKs": SkillInfo(LLM, F, "Official LLM provider SDKs (either one is accepted).", None),
    "LangChain": SkillInfo(LLM, I, "Framework for building LLM applications.", "https://www.langchain.com"),
    "RAG": SkillInfo(LLM, I, "Retrieval-augmented generation over your own documents.", None),
    "VectorDB": SkillInfo(LLM, I, "Vector databases for embedding search.", None),
    "LlamaIndex": SkillInfo(LLM, I, "Data framework for RAG applications.", "https://www.llamaindex.ai"),
    "Ollama": SkillInfo(LLM, I, "Running open models locally.", "https://ollama.com"),
    "n8n": SkillInfo(LLM, I, "Workflow automation platform with AI nodes.", "https://n8n.io"),
    "Agent 365": SkillInfo(LLM, I, "Microsoft agent tooling.", None),
    "Agents": SkillInfo(LLM, A, "LLM agents that plan and call tools.", None),
    "LangGraph": SkillInfo(LLM, A, "Graph-based orchestration of LLM agents.", "https://www.langchain.com/langgraph"),
    "CrewAI": SkillInfo(LLM, A, "Multi-agent framework.", "https://www.crewai.com"),
    "AutoGen": SkillInfo(LLM, A, "Multi-agent framework by Microsoft.", "https://microsoft.github.io/autogen/"),
    "MCP": SkillInfo(LLM, A, "Model Context Protocol for connecting tools to LLMs.", "https://modelcontextprotocol.io"),
    "vLLM": SkillInfo(LLM, A, "High-throughput LLM serving engine.", "https://docs.vllm.ai"),

    # ---- Cloud & MLOps ----
    "AWS/Azure": SkillInfo(CLOUD, I, "Cloud platform (either one is accepted).", None),
    "AWS": SkillInfo(CLOUD, I, "Amazon Web Services cloud.", "https://aws.amazon.com"),
    "Azure": SkillInfo(CLOUD, I, "Microsoft Azure cloud.", "https://learn.microsoft.com/azure/"),
    "Docker": SkillInfo(CLOUD, I, "Packaging applications in containers.", "https://docs.docker.com"),
    "CI/CD": SkillInfo(CLOUD, I, "Automated testing and deployment pipelines.", None),
    "MLflow": SkillInfo(CLOUD, I, "Experiment tracking and model registry.", "https://mlflow.org"),
    "Ingestion": SkillInfo(CLOUD, I, "Loading data from sources into pipelines.", None),
    "MLOps": SkillInfo(CLOUD, A, "Operating ML models in production.", None),
    "Kubernetes": SkillInfo(CLOUD, A, "Container orchestration.", "https://kubernetes.io"),
    "Model Deploying": SkillInfo(CLOUD, A, "Serving models in production.", None),
    "Model Maintenance": SkillInfo(CLOUD, A, "Monitoring and updating deployed models.", None),
    "Data Engineering": SkillInfo(CLOUD, A, "Building reliable data pipelines.", None),

    # ---- Software engineering ----
    "API": SkillInfo(SOFTWARE, F, "Building and consuming (REST) APIs.", None),
    "Git": SkillInfo(SOFTWARE, F, "Version control.", "https://git-scm.com"),
    "GitHub": SkillInfo(SOFTWARE, F, "Code hosting and collaboration.", "https://docs.github.com"),
    "Pytest": SkillInfo(SOFTWARE, F, "Testing framework for Python.", "https://docs.pytest.org"),
    "React": SkillInfo(SOFTWARE, I, "Front-end UI library.", "https://react.dev"),
    "NodeJS": SkillInfo(SOFTWARE, I, "JavaScript runtime for back-ends.", "https://nodejs.org"),
    "Django": SkillInfo(SOFTWARE, I, "Python web framework.", "https://www.djangoproject.com"),
    ".NET": SkillInfo(SOFTWARE, I, "Microsoft application platform.", "https://learn.microsoft.com/dotnet/"),
    "Full Stack": SkillInfo(SOFTWARE, A, "Front-end, back-end and database together.", None),
    "System Design": SkillInfo(SOFTWARE, A, "Architecture of scalable systems.", None),

    # ---- Data & BI tools ----
    "Excel": SkillInfo(DATA_BI, F, "Spreadsheet analysis.", None),
    "PowerBI": SkillInfo(DATA_BI, F, "Business intelligence dashboards.", "https://learn.microsoft.com/power-bi/"),
    "SAP": SkillInfo(DATA_BI, I, "Enterprise resource planning software.", "https://www.sap.com"),
}

UNKNOWN_SKILL = SkillInfo(OTHER, I, "", None)


def skill_info(skill: str) -> SkillInfo:
    """Catalog entry for ``skill`` (a neutral default for unknown skills)."""
    return SKILL_CATALOG.get(skill, UNKNOWN_SKILL)
