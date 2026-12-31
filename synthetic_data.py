import json
import random
import textwrap

from string import Template
from itertools import combinations

from tool_sets import generate_tools_tags, TOOLS


synthetic_groups = [
    {
        "target": "revenue",
        "related": ["units_sold", "price_per_unit", "discount", "shipping_cost", "tax_rate"],
        "generated": [
            ["multiply", ["units_sold", "price_per_unit"], "subtotal"],
            ["multiply", ["units_sold", "price_per_unit", "discount"], "discount_amount"],
        ],
        "unrelated": ["location", "customer_name"]
    },
    {
        "target": "conversion_rate",
        "related": ["page_views", "unique_visitors", "add_to_carts", "purchases", "bounce_rate"],
        "generated": [
            ["divide", ["add_to_carts", "unique_visitors"], "visitor_to_cart_rate"],
            ["divide", ["purchases", "add_to_carts"], "cart_to_purchase_rate"],
            ["divide", ["page_views", "unique_visitors"], "average_session_duration"]
        ],
        "unrelated": ["traffic_source", "browser_type"]
    },
    {
        "target": "performance_score",
        "related": ["sales", "customer_satisfaction_score", "projects_completed", "training_hours", "years_of_experience"],
        "generated": [
            ["divide", ["sales", "projects_completed"], "sales_per_project"],
            ["divide", ["training_hours", "years_of_experience"], "training_efficiency"],
            ["divide", ["projects_completed", "years_of_experience"], "average_project_completion_time"]
        ],
        "unrelated": ["department", "employee_level"]
    },
    {
        "target": "return_on_ad_spend",
        "related": ["ad_spend", "website_visits", "leads_generated", "sales_generated", "click_through_rate"],
        "generated": [
            ["divide", ["ad_spend", "website_visits"], "cost_per_website_visit"],
            ["divide", ["leads_generated", "website_visits"], "lead_conversion_rate"],
            ["divide", ["sales_generated", "leads_generated"], "sales_conversion_rate"]
        ],
        "unrelated": ["campaign_type", "target_audience"]
    },
    {
        "target": "loan_approval_status",
        "related": ["loan_amount", "annual_income", "credit_score", "debt_to_income_ratio", "years_of_employment"],
        "generated": [
            ["divide", ["annual_income", "loan_amount"], "income_per_loan_ratio"],
            ["divide", ["credit_score", "years_of_employment"], "credit_score_per_year_of_employment"],
            ["divide", ["loan_amount", "annual_income"], "loan_to_income_ratio"]
        ],
        "unrelated": ["loan_purpose", "property_type"]
    },
    {
        "target": "customer_satisfaction_rating",
        "related": ["number_of_orders", "average_order_value", "food_cost", "labor_cost", "table_turnover_rate"],
        "generated": [
            ["multiply", ["number_of_orders", "average_order_value"], "total_revenue"],
            ["multiply", ["total_revenue", "food_cost"], "food_cost_total"],
            ["multiply", ["total_revenue", "labor_cost"], "labor_cost_total"]
        ],
        "unrelated": ["cuisine_type", "restaurant_location"]
    },
    {
        "target": "customer_churn_rate",
        "related": ["total_subscribers", "new_subscribers", "cancelled_subscribers", "average_subscription_length", "customer_acquisition_cost"],
        "generated": [
            ["divide", ["new_subscribers", "total_subscribers"], "growth_rate"],
            ["divide", ["cancelled_subscribers", "total_subscribers"], "cancellation_rate"],
            ["divide", ["average_subscription_length", "customer_acquisition_cost"], "subscriber_lifetime_value"]
        ],
        "unrelated": ["subscription_tier", "payment_method"]
    },
    {
        "target": "defect_rate",
        "related": ["total_units_produced", "number_of_defects", "material_cost", "labor_hours", "machine_downtime"],
        "generated": [
            ["divide", ["number_of_defects", "total_units_produced"], "defect_rate"],
            ["divide", ["material_cost", "total_units_produced"], "cost_per_unit"],
            ["divide", ["labor_hours", "total_units_produced"], "labor_cost"]
        ],
        "unrelated": ["production_line", "shift"]
    },
    {
        "target": "energy_efficiency",
        "related": ["square_footage", "number_of_occupants", "average_temperature", "electricity_usage", "gas_usage"],
        "generated": [
            ["divide", ["electricity_usage", "number_of_occupants"], "energy_usage_per_occupant"],
            ["divide", ["electricity_usage", "square_footage"], "energy_usage_per_square_footage"],
            ["divide", ["gas_usage", "number_of_occupants"], "gas_usage_per_occupant"]
        ],
        "unrelated": ["building_type", "insulation_type"]
    },
    {
        "target": "engagement_rate",
        "related": ["number_of_followers", "number_of_posts", "likes", "comments", "shares"],
        "generated": [
            ["add", ["likes", "comments","shares"], "interactions"],
            ["divide", ["interactions", "number_of_followers"], "interactions_per_follower"],
            ["divide", ["interactions", "number_of_posts"], "interactions_per_post"]
        ],
        "unrelated": ["content_category", "posting_time"]
    },
        {
        "target": "exam_score",
        "related": ["total_assignment_score", "attendance_rate", "hours_of_study", "previous_exam_score", "midterm_score"],
        "generated": [
            ["minus", ["exam_score", "previous_exam_score"], "performance_increment"],
            ["divide", ["exam_score", "hours_of_study"], "study_efficiency"],
            ["minus", ["exam_score", "midterm_score"], "midterm_to_final_increament"]
        ],
        "unrelated": ["student_gender", "student_age"]
    },
    {
        "target": "booking_amount",
        "related": ["number_of_days", "price_per_day", "discount_rate", "tax_rate", "number_of_guests"],
        "generated": [
            ["multiply", ["number_of_days", "price_per_day"], "subtotal"],
            ["multiply", ["subtotal", "discount_rate"], "discount_amount"],
            ["multiply", ["subtotal", "tax_rate"], "tax"]
        ],
        "unrelated": ["hotel_type", "rooms_type"]
    },
    {
        "target": "profit",
        "related": ["buying_price", "selling_price", "amount", "commission", "tax_rate"],
        "generated": [
            ["multiply", ["selling_price", "amount"], "subtotal"],
            ["multiply", ["subtotal", "tax_rate"], "tax_amount"],
            ["multiply", ["subtotal", "commission"], "commission_amount"]
        ],
        "unrelated": ["stock_name", "trading_platform"]
    },
    {
        "target": "claim_amount",
        "related": ["damage_rate", "property_value", "insurance_coverage", "deductible", "tax"],
        "generated": [
            ["multiply", ["property_value", "damage_rate"], "damage_value"],
            ["multiply", ["property_value", "insurance_coverage"], "insurance_coverage_amount"],
            ["multiply", ["damage_value", "tax"], "after_tax_claim"]
        ],
        "unrelated": ["claim_type", "location"]
    },
    {
        "target": "air_quality_index",
        "related": ["pm25", "pm10", "ozone", "carbon_monoxide", "sulfur_dioxide"],
        "generated": [
            ["add", ["pm25", "pm10"], "total_particulates"],
            ["multiply", ["total_particulates", "ozone"], "pollution_rate"],
            ["add", ["carbon_monoxide", "sulfur_dioxide"], "harmful_gases"]
        ],
        "unrelated": ["location", "time"]
    }
]


def generate_sharegpt_data(
    system_prompt,
    user_query,
    response
):
    return {
        "conversations": [
            {
                "from": "human",
                "value": user_query
            },
            {
                "from": "gpt",
                "value": response
            },
        ],
        "system": system_prompt
    }


def generate_tool_call(generated):
    if generated[0] == "add":
        data = {
            "name": "add_columns", 
            "arguments": {
                "df_path": "./data/fe_data.csv", 
                "columns_to_add": ','.join(generated[1]),
                "add_by": 0
            }
        }
    elif generated[0] == "divide":
        data = {
            "name": "divide_columns",
            "arguments": {
                "df_path": "./data/fe_data.csv",
                "column_up": generated[1][0],
                "column_down": generated[1][1]
            }
        }
    elif generated[0] == "multiply":
        data = {
            "name": "multiple_columns",
            "arguments": {
                "df_path": "./data/fe_data.csv",
                "columns_to_multiple": ",".join(generated[1]),
                "multiple_by": 1
            }
        }
    elif generated[0] == "minus":
        data = {
            "name": "minus_columns",
            "arguments": {
                "df_path": "./data/fe_data.csv",
                "column_left": generated[1][0],
                "column_right": generated[1][1],
                "minus_by": 0
            }
        }
    elif generated[0] == "remove_columns":
        data = {
            "name": "remove_columns",
            "arguments": {
                "df_path": "./data/fe_data.csv",
                "columns_to_remove": ",".join(generated[1])
            }
        }
    return str(data).replace("\n", "")


def generate_synthetic_data(group: dict):
    fake_system_prompt = Template(textwrap.dedent("""
        You are Qwen, created by Alibaba Cloud. You are a helpful assistant.
        Current Date: 2024-09-30

        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:

        $tools

        For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
        <tool_call>
        {"name": <function-name>, "arguments": <args-json-object>}
        </tool_call>
    """))
    fake_system_prompt = fake_system_prompt.substitute(tools=generate_tools_tags(TOOLS["feature_engineering"]))

    non_target_cols = group["related"]+group["unrelated"]
    random.shuffle(non_target_cols)
    fake_context = ",".join([group["target"]]+non_target_cols)
    fake_query = "Provided columns are from file at path `./data/fe_data.csv` and is split by comma ','." + \
    f"The target column is {group['target']} and target column should always stay same and not being used or included in any process." + \
    "You need to analyze the column names, guess its meaning and relationship to the target column." + \
    "Try to find the most helpful and related columns and do feature engineering." + \
    "You can only use tools provided to process the file as you need." + \
    "No additional text is allowed."
    
    fake_prompt = f"Answer the question with the columns context provided:\n {fake_context}.\n\nQuestion: {fake_query}"
    
    datas = []
    
    while len(datas) < 20:
        
        selected_groups = random.sample(
            group["generated"], 
            random.randint(1, len(group["generated"]))
        )
        
        fake_gt = ""
        for g in selected_groups:
            fake_gt += "<tool_call>\n"
            fake_gt += generate_tool_call(g)
            fake_gt += "</tool_call>\n"
            
        fake_gt += "<tool_call>\n"
        fake_gt += generate_tool_call(
            [
                "remove_columns", 
                random.sample(
                    group["unrelated"], 
                    random.randint(1, len(group["unrelated"]))
                )
            ]
        )
        fake_gt += "</tool_call>\n"
        
        data = generate_sharegpt_data(
            system_prompt=fake_system_prompt,
            user_query=fake_prompt,
            response=fake_gt
        )
        datas.append(data)
        
    return datas
    
    
if __name__ == "__main__":
    
    json_datas = []
    
    for group in synthetic_groups:
        json_datas += generate_synthetic_data(group)
        
    random.shuffle(json_datas)
        
    with open("synthetic_data.jsonl", "w") as f:
        for json_data in json_datas:
            json.dump(json_data, f)
            f.write("\n")
    