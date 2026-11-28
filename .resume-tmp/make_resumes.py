"""Build tailored one-page resumes from the jobright skill's resume-master.tex (Jake's template)."""
import os, sys

MASTER = r"C:/Users/amand/OneDrive/ClaudeSkills/jobright/resume-master.tex"
OUT = sys.argv[1]
src = open(MASTER, encoding="utf-8").read()
head = src[: src.index("\\begin{document}")]

HEADING = r"""\begin{document}
\begin{center}
    \textbf{\Huge \scshape Amanda Cai} \\ \vspace{1pt}
    \small 425-365-1356 $|$ \href{mailto:cailovelies@gmail.com}{\underline{cailovelies@gmail.com}} $|$
    \href{https://www.linkedin.com/in/amanda-cai-5a0b4a264}{\underline{linkedin.com/in/amanda-cai-5a0b4a264}} $|$
    \href{https://github.com/sleepypanda25}{\underline{github.com/sleepypanda25}}
\end{center}
"""


def edu(courses, ctd_skills=None):
    ctd = (r"\resumeItem{\textbf{Skills}: " + ctd_skills + "}") if ctd_skills else \
        r"\resumeItem{Weekly lessons and coding assignments and 1-2 capstone projects throughout course showcasing skills.}"
    return r"""\section{Education}
  \resumeSubHeadingListStart
    \resumeSubheading
      {University of Washington, Seattle}{Seattle, WA}
      {Bachelor of Science in Computer Science \textbf{GPA: 3.89}}{Jun. 2028}
      \resumeItemListStart
        \resumeItem{\textbf{Achievements}: Research Assistant, Member of UW Lavin Entrepreneurship Program, Outreach Manager of Mahjong Society, Project Lead in Husky Coding Project}
        \resumeItem{\textbf{Courses}: """ + courses + r"""}
      \resumeItemListEnd
    \resumeSubheading
      {Code the Dream}{Online Bootcamp}
      {Data Engineering Track}{Mar. 2026 -- Sep. 2026}
      \resumeItemListStart
        """ + ctd + r"""
      \resumeItemListEnd
  \resumeSubHeadingListEnd
"""


def sub(title, date, org, loc, items):
    body = "\n".join(r"        \resumeItem{" + i + "}" for i in items)
    return r"""    \resumeSubheading
      {""" + title + "}{" + date + r"""}
      {""" + org + "}{" + loc + r"""}
      \resumeItemListStart
""" + body + r"""
      \resumeItemListEnd
"""


def proj(name, tools, date, items):
    body = "\n".join(r"            \resumeItem{" + i + "}" for i in items)
    return r"""      \resumeProjectHeading
          {\textbf{""" + name + r"""} $|$ \emph{""" + tools + "}}{" + date + r"""}
          \resumeItemListStart
""" + body + r"""
          \resumeItemListEnd
"""


def section(name, entries):
    return "\\section{" + name + "}\n  \\resumeSubHeadingListStart\n" + "".join(entries) + "  \\resumeSubHeadingListEnd\n"


def skills(lines):
    rows = " \\\\\n".join(r"     \textbf{" + k + "}{: " + v + "}" for k, v in lines)
    return r"""\section{Technical Skills}
 \begin{itemize}[leftmargin=0.15in, label={}]
    \small{\item{
""" + rows + r"""
    }}
 \end{itemize}
"""


def L(url, text=None):
    return r"\emph{\href{" + url + "}{" + (text or url) + "}}"


OCE = "https://ocetrac.readthedocs.io/en/latest/"
WEA = "https://github.com/sleepypanda25/Weather-Around-the-World"
HUS = "https://github.com/hcp-uw/plan-with-husky"
KAG = "https://www.kaggle.com/code/sleepyeepypanda/ctd-python-data-pipeline-amanda-cai"
KAG_TXT = "kaggle.com/code/sleepyeepypanda/ctd-python-data-pipeline-amanda-cai"


def research(items):
    return sub("Research Assistant", "Oct. 2026 -- Present", "Ocetrac - PhD student Cassia Cai at UW", "Seattle, WA",
               [L(OCE)] + items)


def kleo(items):
    return sub("Chief Marketing Officer, Marketing Lead", "Jun. 2026 -- Oct. 2026", "KleoKlaw", "Seattle, WA", items)


def adam(items):
    return sub("Head of Business Development", "Jan. 2026 -- Jun. 2026", "Adam Biotech", "Seattle, WA", items)


KLEO_DESC = r"\textbf{Description}: Startup developing an AI tool that automates the entire job application process."
KLEO_VIDEO = "Composed launch video with nearly 200k views through analyzing virality features and storyboard planning."
KLEO_X = "Grew personal brand on X to 300+ followers through identifying interests and pain points of target audience."
ADAM_DESC = r"\textbf{Description}: Biotech startup developing a toolhead with sensors and AI failure detection for 3D bioprinters."
ADAM_AWARD = r"Won \textbf{Best Emerging Tech Big Picture Award (\$5000)} at Dempsey Startup Competition"
ADAM_LEAD = "Led 6 teammates through Sweet 16 Round at Dempsey through overseeing composition of competition materials."
ADAM_INV = "Connected with 15+ potential investors by effectively promoting company situation and networking."
RES_DESC = r"\textbf{Description}: Open-source Python package that finds and tracks extreme ocean events."
RES_DOCS = "High documentation accuracy maintained through thorough proofreading of tutorials and overview."
RES_TEST = "Guaranteed accurate morphological cleaning and temporal tracking by reworking test functions using Python."

variants = {}

# DATA: data science / BI / data analyst roles
variants["data"] = (
    edu("Data Management, Probability, Statistics, Linear Algebra, Data Structures and Algorithms, Computer Architecture",
        "Python, SQL, Pandas, NumPy, Streamlit, REST APIs, GitHub, data wrangling, data analysis, data visualization, ethical web scraping")
    + section("Projects", [
        proj("Weather Around the World", "Python, Pandas, SQL, Selenium, Plotly, Streamlit", "Jul. 2026 -- Sep. 2026", [
            L(WEA),
            "Cleaned, analyzed, and visualized global weather and temperature data ethically web scraped with Selenium.",
            "Built an interactive Streamlit dashboard and identified data trends using Python, Pandas, SQL, and Plotly with data wrangling and aggregation."]),
        proj("Global Superstore Data Pipeline", "Python, Pandas, NumPy, Matplotlib", "Jul. 2026 -- Aug. 2026", [
            L(KAG, KAG_TXT),
            "Built a Python data pipeline that cleans, transforms, and analyzes a 50k-row sales dataset, then documented and visualized profit performance trends and business insights."]),
    ])
    + section("Experience", [
        research([RES_DESC, RES_TEST, RES_DOCS]),
        adam([ADAM_DESC, ADAM_AWARD, ADAM_INV]),
        kleo([KLEO_DESC, KLEO_VIDEO]),
    ])
    + skills([
        ("Languages", "Python, SQL (MySQL), Java, C, JavaScript, HTML/CSS"),
        ("Data", "Data Analysis, Data Science, Data Engineering, Data Visualization, Data Wrangling, Data Pipelines, Statistics, Probability, Linear Algebra"),
        ("Libraries \\& Tools", "Pandas, NumPy, Matplotlib, Plotly, Streamlit, Selenium, Xarray, Dask, Excel, Git/GitHub"),
        ("Other", "REST APIs, OOP, Software Development Life Cycle, Business Development"),
    ])
)

# SWE: software / devops / platform / support engineering
variants["swe"] = (
    edu("Data Structures and Algorithms, Computer Architecture, Data Management, Probability, Statistics, Linear Algebra")
    + section("Projects", [
        proj("Plan with Husky", "Java, Spring Boot, SQL, React, JavaScript, HTML, CSS", "Sep. 2025 -- Jun. 2026", [
            L(HUS),
            r"\textbf{Description}: Gamified schedule planner where users earn points by completing tasks and spend them on their pet husky.",
            "Directed and built the backend in Java and Spring Boot through careful planning with the backend team.",
            "Built MVP full-stack website with React and JavaScript while managing a team of 4 entry-level developers, leading meetings, and allocating responsibilities."]),
        proj("Weather Around the World", "Python, Pandas, SQL, Selenium, Streamlit", "Jul. 2026 -- Sep. 2026", [
            L(WEA),
            "Built an interactive Streamlit dashboard for global weather data ethically web scraped with Selenium, and identified trends using Python, Pandas, and SQL."]),
    ])
    + section("Experience", [
        research([RES_DESC, RES_TEST, RES_DOCS]),
        adam([ADAM_DESC, ADAM_AWARD, ADAM_INV]),
        kleo([KLEO_DESC, KLEO_VIDEO]),
    ])
    + skills([
        ("Languages", "Java, Python, C, SQL (MySQL), JavaScript, HTML/CSS, x86-64 Assembly Language"),
        ("Frameworks \\& Tools", "Spring Boot, React, Node.js, REST APIs, Git/GitHub, Streamlit, Selenium"),
        ("Technical", "Data Structures and Algorithms, OOP, Software Development Life Cycle, Testing, Data Engineering, Data Analysis"),
        ("Libraries", "Pandas, NumPy, Matplotlib, Xarray, Dask"),
    ])
)

# PM: product management / operations
variants["pm"] = (
    edu("Data Structures and Algorithms, Data Management, Probability, Statistics, Linear Algebra, Computer Architecture")
    + section("Experience", [
        kleo([KLEO_DESC, KLEO_VIDEO, KLEO_X]),
        adam([ADAM_DESC, ADAM_AWARD, ADAM_LEAD, ADAM_INV]),
        research([RES_DESC, RES_TEST, RES_DOCS]),
    ])
    + section("Projects", [
        proj("Plan with Husky", "Java, Spring Boot, SQL, React, JavaScript", "Sep. 2025 -- Jun. 2026", [
            L(HUS),
            r"\textbf{Description}: Gamified schedule planner where users earn points by completing tasks and spend them on their pet husky.",
            "Successfully built MVP website through overseeing development and managing team of 4 entry-level developers.",
            "Fostered open communication with team, led team meetings, and allocated responsibilities."]),
        proj("Weather Around the World", "Python, Pandas, Streamlit", "Jul. 2026 -- Sep. 2026", [
            L(WEA),
            "Built interactive visualizations and dashboard for ethically web scraped global weather data, and identified data trends."]),
    ])
    + skills([
        ("Product \\& Business", "Product Development, Business Development, Marketing, Storyboarding, Team Leadership, Communication"),
        ("Technical", "Python, SQL, Java, JavaScript, React, Spring Boot, Data Analysis, Data Visualization, Software Development Life Cycle"),
        ("Other", "Pandas, NumPy, Streamlit, Excel, Probability, Statistics, Linear Algebra"),
    ])
)

# BIZ: investor relations / capital formation / business roles
variants["biz"] = (
    edu("Probability, Statistics, Linear Algebra, Data Management, Data Structures and Algorithms")
    + section("Experience", [
        adam([ADAM_DESC, ADAM_INV, ADAM_AWARD, ADAM_LEAD]),
        kleo([KLEO_DESC, KLEO_VIDEO, KLEO_X]),
        research([RES_DESC, RES_DOCS, RES_TEST]),
    ])
    + section("Projects", [
        proj("Weather Around the World", "Python, Pandas, Streamlit", "Jul. 2026 -- Sep. 2026", [
            L(WEA),
            "Cleaned, analyzed, and visualized global weather data and presented trends in an interactive dashboard."]),
        proj("Global Superstore Data Pipeline", "Python, Pandas, NumPy, Matplotlib", "Jul. 2026 -- Aug. 2026", [
            L(KAG, KAG_TXT),
            "Analyzed a 50k-row sales dataset and documented profit performance trends and business insights."]),
    ])
    + skills([
        ("Business", "Business Development, Investor Outreach, Networking, Business Plan Writing, Marketing, Team Leadership"),
        ("Analytical", "Excel, Python, SQL, Pandas, Data Analysis, Data Visualization, Probability, Statistics"),
        ("Languages", "Mandarin Chinese (fluent)"),
    ])
)

os.makedirs(OUT, exist_ok=True)
for k, body in variants.items():
    open(os.path.join(OUT, k + ".tex"), "w", encoding="utf-8").write(head + HEADING + "\n" + body + "\n\\end{document}\n")
print(sorted(variants))
