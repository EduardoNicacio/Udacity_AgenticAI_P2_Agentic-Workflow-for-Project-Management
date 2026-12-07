"""
Product Specification Workflow Script
------------------------------------

This script orchestrates a multi-agent workflow that transforms a product specification into concrete development tasks.
It uses four types of agents:

1. **ActionPlanningAgent** - parses the user prompt and produces high-level steps.
2. **KnowledgeAugmentedPromptAgent** - generates content (user stories, features, or tasks) based on a persona and knowledge base.
3. **EvaluationAgent** - validates the output of a Knowledge agent against predefined criteria.
4. **RoutingAgent** - routes each step to the appropriate support function.

The workflow proceeds as follows:

* The user supplies a prompt describing what they want (e.g., a complete development plan
  containing user stories, product features, and engineering tasks).
* `ActionPlanningAgent` extracts actionable steps from that prompt.
* For each step, `RoutingAgent` determines which role should handle it and calls the corresponding support function.
* Each support function obtains a response from its Knowledge agent and then validates it with its Evaluation agent.
  Earlier artifacts (user stories, product features) are shared between steps through a small
  `workflow_context` dictionary so that each role builds on the work of the previous roles.
* A consolidated final plan is printed containing all three required components:
  user stories, product features, and engineering tasks for the Email Router.

The script is intended to be run as a standalone module. All configuration (API keys, file paths) is loaded from environment variables or local files.
"""

# ------------------------------------------------------------------
# Imports
# ------------------------------------------------------------------

from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)

import os
import sys
import logging
from dotenv import load_dotenv

# ------------------------------------------------------------------
# Logging setup
# ------------------------------------------------------------------

# Ensure logs directory exists
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,  # INFO is sufficient; DEBUG can be enabled if needed
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/phase_2.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Environment / constants
# ------------------------------------------------------------------

load_dotenv()

# Retrieve OpenAI API key from environment variables; sets constants for Vocareum Uri and Model name
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    logger.error("Missing required environment variable: OPENAI_API_KEY")
    sys.exit(1)

# ------------------------------------------------------------------
# Load product spec document
# ------------------------------------------------------------------

try:
    with open("Product-Spec-Email-Router.txt", "r") as file:
        product_spec = file.read()
except FileNotFoundError:
    logger.exception(
        "Product specification file 'Product-Spec-Email-Router.txt' not found."
    )
    sys.exit(1)
except PermissionError:
    logger.exception("Permission denied while reading 'Product-Spec-Email-Router.txt'.")
    sys.exit(1)

# ------------------------------------------------------------------
# Instantiate all the agents
# ------------------------------------------------------------------

try:
    # Action Planning Agent
    knowledge_action_planning = (
        "Stories are defined from a product spec by identifying a "
        "persona, an action, and a desired outcome for each story. "
        "Each story represents a specific functionality of the product "
        "described in the specification. \n"
        "Features are defined by grouping related user stories. \n"
        "Tasks are defined for each story and represent the engineering "
        "work required to develop the product. \n"
        "A development Plan for a product contains all these components"
    )
    action_planning_agent = ActionPlanningAgent(
        openai_api_key=OPENAI_API_KEY, knowledge=knowledge_action_planning
    )

    # Product Manager - Knowledge Augmented Prompt Agent
    persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
    knowledge_product_manager = (
        "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
        "The sentences always start with: As a "
        "Write several stories for the product spec below, where the personas are the different users of the product. "
        f"{product_spec}"
    )
    product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_product_manager,
        knowledge=knowledge_product_manager,
    )

    # Product Manager - Evaluation Agent
    persona_product_manager_eval = (
        "You are an evaluation agent that checks the answers of other worker agents."
    )
    evaluation_criteria_product_manager = (
        "The answer should be stories that follow the following structure: "
        "As a [type of user], I want [an action or feature] so that [benefit/value]. "
        "The stories must be specific to the Email Router product described in its specification."
    )
    product_manager_evaluation_agent = EvaluationAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_product_manager_eval,
        evaluation_criteria=evaluation_criteria_product_manager,
        worker_agent=product_manager_knowledge_agent,
        max_interactions=10,
    )

    # Program Manager - Knowledge Augmented Prompt Agent
    persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
    knowledge_program_manager = (
        "Features of a product are defined by organizing similar user stories into cohesive groups. "
        "Every feature must be specific to the product described in the specification below and must "
        "be written as four lines that each start with exactly one of these labels: "
        "'Feature Name:', 'Description:', 'Key Functionality:', 'User Benefit:'. "
        "Do not rename the labels and do not use markdown headings instead of them. \n"
        f"{product_spec}"
    )
    program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_program_manager,
        knowledge=knowledge_program_manager,
    )

    # Program Manager - Evaluation Agent
    persona_program_manager_eval = (
        "You are an evaluation agent that checks the answers of other worker agents."
    )
    program_manager_evaluation_agent = EvaluationAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_program_manager_eval,
        evaluation_criteria=(
            "The answer should be product features that follow the following structure: "
            "Feature Name: A clear, concise title that identifies the capability\n"
            "Description: A brief explanation of what the feature does and its purpose\n"
            "Key Functionality: The specific capabilities or actions the feature provides\n"
            "User Benefit: How this feature creates value for the user\n"
            "Every feature must contain all four fields labeled exactly 'Feature Name:', "
            "'Description:', 'Key Functionality:', and 'User Benefit:'; a feature that renames a "
            "label (for example writes 'Feature 1:' as a heading instead of 'Feature Name:') or "
            "omits a field does not meet the criteria. In addition, every feature must be specific "
            "to the Email Router product (for example email ingestion, message classification and "
            "routing logic, response generation, or the monitoring dashboard), not a generic "
            "software feature."
        ),
        worker_agent=program_manager_knowledge_agent,
        max_interactions=10,
    )

    # Development Engineer - Knowledge Augmented Prompt Agent
    persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
    knowledge_dev_engineer = (
        "Development tasks are defined by identifying what needs to be built to implement each user story. "
        "Every task must be specific to the Email Router product described in the specification below and "
        "must target real components of that product, such as email ingestion, message classification and "
        "routing logic, response generation, knowledge base integration, and the monitoring dashboard. "
        "Each task must contain all seven of these fields, in this order, each on its own line and each "
        "starting with exactly this label: 'Task ID:', 'Task Title:', 'Related User Story:', "
        "'Description:', 'Acceptance Criteria:', 'Estimated Effort:', 'Dependencies:'. "
        "Never rename a label (for example write 'Task Title:', not 'Task:') and never omit the "
        "'Description:' field. The Related User Story field must quote the user story the task "
        "implements using the full form: "
        "As a [type of user], I want [an action or feature] so that [benefit/value]. \n"
        f"{product_spec}"
    )
    development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_dev_engineer,
        knowledge=knowledge_dev_engineer,
    )

    # Development Engineer - Evaluation Agent
    persona_dev_engineer_eval = (
        "You are an evaluation agent that checks the answers of other worker agents."
    )
    development_engineer_evaluation_agent = EvaluationAgent(
        openai_api_key=OPENAI_API_KEY,
        persona=persona_dev_engineer_eval,
        evaluation_criteria=(
            "The answer should be tasks following this exact structure: "
            "Task ID: A unique identifier for tracking purposes\n"
            "Task Title: Brief description of the specific development work\n"
            "Related User Story: Reference to the parent user story\n"
            "Description: Detailed explanation of the technical work required\n"
            "Acceptance Criteria: Specific requirements that must be met for completion\n"
            "Estimated Effort: Time or complexity estimation\n"
            "Dependencies: Any tasks that must be completed first\n"
            "Every task must contain all seven fields labeled exactly 'Task ID:', 'Task Title:', "
            "'Related User Story:', 'Description:', 'Acceptance Criteria:', 'Estimated Effort:', "
            "and 'Dependencies:'; a task that renames a label (for example 'Task:' instead of "
            "'Task Title:') or omits a field such as 'Description:' does not meet the criteria. "
            "In addition, every task must be specific to the Email Router product (for example email "
            "ingestion, message classification and routing logic, response generation, knowledge base "
            "integration, or the monitoring dashboard). Generic tasks such as user authentication, "
            "password reset, or user profile pages are not acceptable. The Related User Story field "
            "must quote an actual user story from the plan in the form: "
            "As a [type of user], I want [an action or feature] so that [benefit/value]."
        ),
        worker_agent=development_engineer_knowledge_agent,
        max_interactions=10,
    )
except Exception as e:
    logger.exception("Failed to instantiate one or more agents.")
    sys.exit(1)

# ------------------------------------------------------------------
# Shared workflow context
# ------------------------------------------------------------------

# Carries validated artifacts from one step to the next so that each role
# builds on the previous role's work: the Program Manager groups the user
# stories generated by the Product Manager into features, and the Development
# Engineer maps its tasks back to those stories and features.
workflow_context = {
    "user_stories": "",
    "product_features": "",
}

# The first validated artifact produced by each role; assembled into the
# consolidated final plan printed at the end of the workflow.
role_outputs = {
    "Product Manager": "",
    "Program Manager": "",
    "Development Engineer": "",
}


# ------------------------------------------------------------------
# Support functions for routing
# ------------------------------------------------------------------


def product_manager_support_function(query: str) -> str:
    """
    Generate and validate user stories for the given query.

    Parameters
    ----------
    query : str
        A step extracted by the ActionPlanningAgent that requires user story generation.

    Returns
    -------
    str
        The validated user stories produced by the Product Manager Knowledge agent.
        The stories are also stored in ``workflow_context`` and ``role_outputs`` so
        the Program Manager and Development Engineer can build on them.
    """
    print(f"Product Manager support function called with query: {query}")
    try:
        agent_response = product_manager_knowledge_agent.respond(input_text=query)
        print(f"Knowledge agent response (PM): {agent_response}")  # type: ignore
    except Exception as e:
        logger.exception("Error while generating user stories.")
        return f"[ERROR] Failed to generate user stories for query: {query}"

    try:
        model_evaluation = product_manager_evaluation_agent.evaluate(agent_response)
        print(f"Evaluation result (PM): {model_evaluation.get("final_response", "")}")  # type: ignore
    except Exception as e:
        logger.exception("Error while evaluating user stories.")
        return f"[ERROR] Failed to evaluate user stories for query: {query}"

    final_response = model_evaluation.get("final_response", "")
    if final_response:
        # Keep the first validated story set; it is the canonical one for the plan.
        if not workflow_context["user_stories"]:
            workflow_context["user_stories"] = final_response
        if not role_outputs["Product Manager"]:
            role_outputs["Product Manager"] = final_response
    return final_response


def program_manager_support_function(query: str) -> str:
    """
    Generate and validate feature descriptions for the given query.

    Parameters
    ----------
    query : str
        A step extracted by the ActionPlanningAgent that requires feature extraction.

    Returns
    -------
    str
        The validated feature set produced by the Program Manager Knowledge agent.
        The features are also stored in ``workflow_context`` and ``role_outputs`` so
        the Development Engineer can map its tasks to them.
    """
    print(f"Program Manager support function called with query: {query}")

    # Ground the feature definitions in the user stories generated earlier in
    # the run, so features group the plan's actual stories (falls back to the
    # product spec in the agent's knowledge if no stories exist yet).
    enriched_query = query
    if workflow_context["user_stories"]:
        enriched_query = (
            "Group the following user stories into product features for the Email Router. "
            "Follow the required feature structure.\n\n"
            f"User stories:\n{workflow_context['user_stories']}\n\n"
            f"Step to perform: {query}"
        )

    try:
        agent_response = program_manager_knowledge_agent.respond(input_text=enriched_query)
        print(f"Knowledge agent response (ProgMgr): {agent_response}")  # type: ignore
    except Exception as e:
        logger.exception("Error while generating features.")
        return f"[ERROR] Failed to generate features for query: {query}"

    try:
        model_evaluation = program_manager_evaluation_agent.evaluate(agent_response)
        print(f"Evaluation result (ProgMgr): {model_evaluation.get("final_response", "")}")  # type: ignore
    except Exception as e:
        logger.exception("Error while evaluating features.")
        return f"[ERROR] Failed to evaluate features for query: {query}"

    final_response = model_evaluation.get("final_response", "")
    if final_response:
        if not workflow_context["product_features"]:
            workflow_context["product_features"] = final_response
        if not role_outputs["Program Manager"]:
            role_outputs["Program Manager"] = final_response
    return final_response


def development_engineer_support_function(query: str) -> str:
    """
    Generate and validate development tasks for the given query.

    Parameters
    ----------
    query : str
        A step extracted by the ActionPlanningAgent that requires task extraction.

    Returns
    -------
    str
        The validated list of development tasks produced by the Development Engineer Knowledge agent.
        The tasks are also stored in ``role_outputs`` for the consolidated final plan.
    """
    print(f"Development Engineer support function called with query: {query}")

    # Ground the tasks in the artifacts generated earlier in the run so every
    # task maps to a real Email Router user story and feature (falls back to
    # the product spec in the agent's knowledge if no artifacts exist yet).
    context_parts = []
    if workflow_context["user_stories"]:
        context_parts.append(f"User stories:\n{workflow_context['user_stories']}")
    if workflow_context["product_features"]:
        context_parts.append(f"Product features:\n{workflow_context['product_features']}")

    enriched_query = query
    if context_parts:
        enriched_query = (
            "Define the engineering tasks for the Email Router based on this context. "
            "Each task must reference the user story it implements by quoting it in the "
            "'Related User Story' field.\n\n"
            + "\n\n".join(context_parts)
            + f"\n\nStep to perform: {query}"
        )

    try:
        agent_response = development_engineer_knowledge_agent.respond(input_text=enriched_query)
        print(f"Knowledge agent response (DevEng): {agent_response}")  # type: ignore
    except Exception as e:
        logger.exception("Error while generating tasks.")
        return f"[ERROR] Failed to generate tasks for query: {query}"

    try:
        model_evaluation = development_engineer_evaluation_agent.evaluate(agent_response)
        print(f"Evaluation result (DevEng): {model_evaluation.get("final_response", "")}")  # type: ignore
    except Exception as e:
        logger.exception("Error while evaluating tasks.")
        return f"[ERROR] Failed to evaluate tasks for query: {query}"

    final_response = model_evaluation.get("final_response", "")
    if final_response and not role_outputs["Development Engineer"]:
        role_outputs["Development Engineer"] = final_response
    return final_response


# ------------------------------------------------------------------
# Routing Agent
# ------------------------------------------------------------------

try:
    routing_agent = RoutingAgent(
        openai_api_key=OPENAI_API_KEY,
        agents=[
            {
                "name": "Product Manager",
                "description": (
                    "Responsible for defining product personas and user stories only, by writing "
                    "sentences for the users of the product that start with 'As a' in the form: "
                    "As a [type of user], I want [an action or feature] so that [benefit/value]. "
                    "Reads the product specification to identify the users of the product. "
                    "Does not define features or tasks. Does not group stories."
                ),
                "func": product_manager_support_function,
            },
            {
                "name": "Program Manager",
                "description": (
                    "Responsible for defining product features only, by grouping related user "
                    "stories into cohesive groups. Describes every feature with a Feature Name, "
                    "a Description, Key Functionality, and a User Benefit. "
                    "Does not define user stories. Does not define engineering tasks."
                ),
                "func": program_manager_support_function,
            },
            {
                "name": "Development Engineer",
                "description": (
                    "Responsible for defining development and engineering tasks only, by breaking "
                    "each user story into the concrete engineering work needed to build it. "
                    "Describes every task with a Task ID, Task Title, Related User Story, "
                    "Description, Acceptance Criteria, Estimated Effort, and Dependencies. "
                    "Does not define user stories. Does not define product features."
                ),
                "func": development_engineer_support_function,
            },
        ],
    )
except Exception as e:
    logger.exception("Failed to instantiate RoutingAgent.")
    sys.exit(1)

# ------------------------------------------------------------------
# Run the workflow
# ------------------------------------------------------------------

print("*** Workflow execution started. ***\n\n")

# Ask for a full plan so the ActionPlanningAgent extracts one step per plan
# component (user stories, product features, engineering tasks); each step is
# then routed to the role that owns that component.
workflow_prompt = (
    "Create a complete development plan for the Email Router product. "
    "The plan must include three parts: user stories, product features, and engineering tasks."
)
print(f"Workflow prompt: {workflow_prompt}")

try:
    # Extract steps from the prompt
    print("Extracting workflow steps using ActionPlanningAgent.")
    workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)

    if not workflow_steps:
        print("No workflow steps were extracted. Exiting.")
        sys.exit(0)

    completed_steps = []
    for step in workflow_steps:
        print(f"Executing step: {step}")
        try:
            result = routing_agent.route(step)
        except Exception as e:
            logger.exception(f"Routing failed for step: {step}")
            result = f"[ERROR] Routing failed for step: {step}"
        completed_steps.append(result)
        print(f"Result of step '{step}': {result}")

    if completed_steps:
        # Consolidated final output: the plan must contain user stories, product
        # features, AND engineering tasks, so the validated artifact produced by
        # each role is assembled into a single plan instead of printing only the
        # last completed step.
        sections = [
            ("USER STORIES (Product Manager)", role_outputs["Product Manager"]),
            ("PRODUCT FEATURES (Program Manager)", role_outputs["Program Manager"]),
            ("ENGINEERING TASKS (Development Engineer)", role_outputs["Development Engineer"]),
        ]
        missing_roles = [title for title, body in sections if not body]
        if missing_roles:
            logger.warning(
                "Workflow finished without output from: %s",
                ", ".join(missing_roles),
            )

        final_output = "\n\n".join(
            f"=== {title} ===\n{body}" for title, body in sections if body
        )
        print(f"Final output:\n{final_output}")
        print("\n*** Workflow execution completed ***\n")
except Exception as e:
    logger.exception("An unexpected error occurred during workflow execution.")
    sys.exit(1)
