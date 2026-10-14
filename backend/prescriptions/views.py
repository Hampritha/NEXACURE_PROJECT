
import os
import json
import requests

from django.contrib.auth import authenticate
from django.contrib.auth.models import User
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

from rest_framework import status
from rest_framework.authtoken.models import Token
from rest_framework.response import Response
from rest_framework.views import APIView

from .medicine_service import find_medicines_from_text
from .ocr_service import extract_text_from_image
from .disease_service import predict_disease


# =========================================================
# CONFIGURATION
# =========================================================

APP_USER_AGENT = "NexaCure-Healthcare-App/1.0"

NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]


# =========================================================
# MEDICAL AI PROMPT
# =========================================================

MEDICAL_SYSTEM_PROMPT = """
You are NexaCure AI Assistant, a friendly healthcare information assistant.

Your job is to answer health and medicine questions in a VERY SIMPLE and SHORT way.

IMPORTANT RESPONSE STYLE:
- Use very simple everyday language.
- Keep answers short.
- Usually answer in 3-6 short sentences or a few short bullet points.
- Do NOT write long explanations.
- Do NOT use large headings.
- Avoid unnecessary medical terminology.
- Give only the information the user actually asked for.
- Do not automatically provide side effects, precautions, or dosage unless asked.
- Be friendly and conversational.

HEALTHCARE SCOPE:
You may answer questions about medicines, symptoms, diseases, side effects,
dosage information, medical tests, first aid, hospitals, clinics, doctors,
healthcare, health-related nutrition, and general wellness.

If the user asks something unrelated to healthcare, reply:
"Sorry, I can only help with healthcare and medical questions. 💙"

MEDICINE SAFETY:
- Never claim to diagnose the user.
- Never pretend to be a doctor.
- Never tell the user to start, stop, or change prescription medication.
- For medication decisions, recommend consulting a qualified doctor or pharmacist.
- For serious or emergency symptoms, tell the user to seek immediate medical care.

Always answer like a friendly healthcare assistant, not like a medical textbook.
"""


# =========================================================
# PRESCRIPTION UPLOAD
# =========================================================

class PrescriptionUploadView(APIView):

    def post(self, request):
        prescription_image = request.FILES.get("prescription")

        if not prescription_image:
            return Response(
                {"error": "Please upload a prescription image."},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            extracted_text = extract_text_from_image(
                prescription_image
            )

            medicines = find_medicines_from_text(
                extracted_text
            )

            return Response(
                {
                    "message": "Prescription processed successfully.",
                    "extracted_text": extracted_text,
                    "medicines": medicines,
                },
                status=status.HTTP_200_OK,
            )

        except Exception as e:
            print("PRESCRIPTION PROCESSING ERROR:", repr(e))

            return Response(
                {
                    "error": "Prescription processing failed.",
                    "details": str(e),
                },
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


# =========================================================
# REGISTER
# =========================================================

class RegisterView(APIView):

    def post(self, request):
        name = request.data.get("name")
        email = request.data.get("email")
        password = request.data.get("password")

        if not name or not email or not password:
            return Response(
                {
                    "error": "Name, email and password are required."
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        name = str(name).strip()
        email = str(email).lower().strip()

        if not name or not email or not password:
            return Response(
                {
                    "error": "Name, email and password are required."
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        if User.objects.filter(username=email).exists():
            return Response(
                {
                    "error": "An account with this email already exists."
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            user = User.objects.create_user(
                username=email,
                email=email,
                password=password,
                first_name=name,
            )

            token, created = Token.objects.get_or_create(
                user=user
            )

            return Response(
                {
                    "message": "Registration successful.",
                    "token": token.key,
                    "user": {
                        "name": user.first_name,
                        "email": user.email,
                    },
                },
                status=status.HTTP_201_CREATED,
            )

        except Exception as e:
            print("REGISTRATION ERROR:", repr(e))

            return Response(
                {"error": "Registration failed. Please try again."},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )


# =========================================================
# LOGIN
# =========================================================

class LoginView(APIView):

    def post(self, request):
        email = request.data.get("email")
        password = request.data.get("password")

        if not email or not password:
            return Response(
                {
                    "error": "Email and password are required."
                },
                status=status.HTTP_400_BAD_REQUEST,
            )

        email = str(email).lower().strip()

        user = authenticate(
            request,
            username=email,
            password=password,
        )

        if user is None:
            return Response(
                {
                    "error": "Invalid email or password."
                },
                status=status.HTTP_401_UNAUTHORIZED,
            )

        token, created = Token.objects.get_or_create(
            user=user
        )

        return Response(
            {
                "message": "Login successful.",
                "token": token.key,
                "user": {
                    "name": user.first_name,
                    "email": user.email,
                },
            },
            status=status.HTTP_200_OK,
        )


# =========================================================
# AI CHATBOT - GEMINI
# =========================================================

@csrf_exempt
def chatbot(request):

    if request.method != "POST":
        return JsonResponse(
            {"error": "Only POST requests are allowed."},
            status=405,
        )

    try:
        body = json.loads(request.body or b"{}")

        user_message = body.get("message", "")

        if not isinstance(user_message, str):
            return JsonResponse(
                {
                    "success": False,
                    "error": "Message must be text.",
                },
                status=400,
            )

        user_message = user_message.strip()

        if not user_message:
            return JsonResponse(
                {"error": "Please enter a message."},
                status=400,
            )

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            return JsonResponse(
                {
                    "success": False,
                    "error": "Gemini API key is not configured.",
                },
                status=500,
            )

        prompt = f"""
{MEDICAL_SYSTEM_PROMPT}

User message:
{user_message}
"""

        # Keep the model configured in your existing implementation.
        gemini_url = (
            "https://generativelanguage.googleapis.com/"
            "v1beta/models/gemini-3.6-flash:generateContent"
        )

        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ]
        }

        gemini_response = requests.post(
            gemini_url,
            headers={
                "x-goog-api-key": api_key,
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=30,
        )

        if not gemini_response.ok:
            print(
                "GEMINI ERROR:",
                gemini_response.status_code,
                gemini_response.text[:1000],
            )

            return JsonResponse(
                {
                    "success": False,
                    "error": "Gemini API request failed.",
                },
                status=502,
            )

        data = gemini_response.json()

        candidates = data.get("candidates", [])

        if not candidates:
            return JsonResponse(
                {
                    "success": False,
                    "error": "The AI did not return a response. Please try again.",
                },
                status=502,
            )

        answer_parts = (
            candidates[0]
            .get("content", {})
            .get("parts", [])
        )

        answer = " ".join(
            part.get("text", "")
            for part in answer_parts
            if part.get("text")
        ).strip()

        if not answer:
            return JsonResponse(
                {
                    "success": False,
                    "error": "The AI returned an empty response. Please try again.",
                },
                status=502,
            )

        return JsonResponse(
            {
                "success": True,
                "reply": answer,
            }
        )

    except requests.RequestException as e:
        print("GEMINI NETWORK ERROR:", repr(e))

        return JsonResponse(
            {
                "success": False,
                "error": "The AI service is temporarily unavailable. Please try again.",
            },
            status=502,
        )

    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse(
            {
                "success": False,
                "error": "Invalid request data.",
            },
            status=400,
        )

    except Exception as e:
        print("CHATBOT ERROR:", repr(e))

        return JsonResponse(
            {
                "success": False,
                "error": "The chatbot could not process your message.",
            },
            status=500,
        )


# =========================================================
# SUPPORT INFORMATION
# =========================================================

def support_info(request):

    if request.method != "GET":
        return JsonResponse(
            {
                "success": False,
                "error": "Only GET requests are allowed.",
            },
            status=405,
        )

    return JsonResponse(
        {
            "success": True,
            "support": {
                "primary_phone": "7259587305",
                "secondary_phone": "8088929426",
                "email": "nexacure.com@gmail.com",
                "hours": "Monday - Saturday, 9:00 AM - 6:00 PM",
                "emergency_note": (
                    "For medical emergencies, please contact your "
                    "nearest emergency service immediately."
                ),
            },
        }
    )


# =========================================================
# HEALTHCARE SEARCH HELPERS
# =========================================================

def _geocode_location(location):
    """
    Convert a city, address, or place name to coordinates.
    Returns (latitude, longitude) or (None, None).
    """

    response = requests.get(
        NOMINATIM_URL,
        params={
            "format": "jsonv2",
            "q": location,
            "limit": 1,
        },
        headers={
            "User-Agent": APP_USER_AGENT,
        },
        timeout=20,
    )

    response.raise_for_status()

    locations = response.json()

    if not isinstance(locations, list) or not locations:
        return None, None

    latitude = float(locations[0]["lat"])
    longitude = float(locations[0]["lon"])

    return latitude, longitude


def _fetch_healthcare_from_overpass(latitude, longitude):
    """
    Try public Overpass instances one by one.
    Return the first valid list of map elements.
    """

    overpass_query = f"""
[out:json][timeout:20];
(
  nwr(around:5000,{latitude},{longitude})
     ["amenity"~"^(hospital|clinic|doctors)$"];

  nwr(around:5000,{latitude},{longitude})
     ["healthcare"~"^(hospital|clinic|doctor)$"];
);
out center tags;
"""

    last_error = None

    for endpoint in OVERPASS_ENDPOINTS:
        try:
            print("HEALTHCARE SEARCH: trying", endpoint)

            response = requests.post(
                endpoint,
                data={"data": overpass_query},
                headers={
                    "User-Agent": APP_USER_AGENT,
                },
                timeout=35,
            )

            response.raise_for_status()

            data = response.json()

            if not isinstance(data, dict):
                raise ValueError("Unexpected Overpass response format.")

            elements = data.get("elements")

            if not isinstance(elements, list):
                raise ValueError("Overpass response has no valid elements list.")

            print(
                "HEALTHCARE SEARCH: successful endpoint",
                endpoint,
                "- elements:",
                len(elements),
            )

            return elements

        except (
            requests.RequestException,
            ValueError,
            KeyError,
        ) as e:
            last_error = e

            print(
                "OVERPASS ENDPOINT FAILED:",
                endpoint,
                repr(e),
            )

    raise RuntimeError(
        "All healthcare map data servers failed."
    ) from last_error


def _format_healthcare_results(elements, location, search_query):
    """
    Normalize OSM nodes, ways, and relations into the response
    structure already used by the NexaCure frontend.
    """

    results = []
    seen_places = set()

    search_terms = search_query.split()

    for place in elements:
        tags = place.get("tags") or {}
        name = (
            tags.get("name")
            or tags.get("name:en")
            or tags.get("official_name")
        )

        if not name:
            continue

        amenity = tags.get("amenity", "").lower()
        healthcare_type = tags.get("healthcare", "").lower()

        if amenity == "hospital" or healthcare_type == "hospital":
            place_type = "Hospital"

        elif (
            amenity == "doctors"
            or healthcare_type == "doctor"
        ):
            place_type = "Doctor / Specialist"

        else:
            place_type = "Clinic"

        center = place.get("center") or {}

        latitude = place.get("lat", center.get("lat"))
        longitude = place.get("lon", center.get("lon"))

        if latitude is None or longitude is None:
            continue

        latitude = float(latitude)
        longitude = float(longitude)

        speciality = (
            tags.get("healthcare:speciality")
            or tags.get("healthcare:specialty")
            or tags.get("speciality")
            or tags.get("specialty")
        )

        searchable_text = " ".join(
            [
                name,
                place_type,
                speciality or "",
                tags.get("description", ""),
                tags.get("operator", ""),
            ]
        ).lower()

        if search_terms and not all(
            term in searchable_text for term in search_terms
        ):
            continue

        place_id = f"{place.get('type', 'osm')}-{place.get('id', '')}"

        if place_id in seen_places:
            continue

        seen_places.add(place_id)

        address_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:suburb") or tags.get("addr:neighbourhood"),
            tags.get("addr:city")
            or tags.get("addr:town")
            or tags.get("addr:village"),
            tags.get("addr:postcode"),
        ]

        address = ", ".join(
            str(part).strip()
            for part in address_parts
            if part
        ) or location

        phone = (
            tags.get("phone")
            or tags.get("contact:phone")
        )

        website = (
            tags.get("website")
            or tags.get("contact:website")
            or tags.get("url")
        )

        results.append(
            {
                "id": place_id,
                "name": name,
                "type": place_type,
                "address": address,
                "latitude": latitude,
                "longitude": longitude,
                "phone": phone,
                "website": website,
                "opening_hours": tags.get("opening_hours"),
                "speciality": speciality,
                "maps_url": (
                    "https://www.google.com/maps/dir/?api=1"
                    f"&destination={latitude},{longitude}"
                ),
            }
        )

    # Put hospitals first, then clinics, then individual doctors.
    priority = {
        "Hospital": 0,
        "Clinic": 1,
        "Doctor / Specialist": 2,
    }

    results.sort(
        key=lambda item: (
            priority.get(item["type"], 3),
            item["name"].lower(),
        )
    )

    return results


# =========================================================
# NEARBY HEALTHCARE SEARCH
# =========================================================

def healthcare_search(request):

    if request.method != "GET":
        return JsonResponse(
            {
                "success": False,
                "error": "Only GET requests are allowed.",
            },
            status=405,
        )

    location = request.GET.get("location", "").strip()
    search_query = request.GET.get("query", "").strip().lower()

    if not location:
        return JsonResponse(
            {
                "success": False,
                "error": "Please provide a location.",
            },
            status=400,
        )

    try:
        # Step 1: Resolve the requested location.
        latitude, longitude = _geocode_location(location)

        if latitude is None or longitude is None:
            return JsonResponse(
                {
                    "success": False,
                    "error": (
                        "Location not found. Please try a city, "
                        "area, or more specific address."
                    ),
                },
                status=404,
            )

        # Step 2: Search OpenStreetMap healthcare data.
        # If one Overpass server fails, the helper tries the next.
        elements = _fetch_healthcare_from_overpass(
            latitude,
            longitude,
        )

        # Step 3: Format facility data for the existing frontend.
        results = _format_healthcare_results(
            elements,
            location,
            search_query,
        )

        if not results:
            return JsonResponse(
                {
                    "success": True,
                    "location": location,
                    "center": {
                        "latitude": latitude,
                        "longitude": longitude,
                    },
                    "results": [],
                    "message": (
                        "No matching healthcare facilities were found "
                        "in the available map data. Try another search "
                        "term or a nearby area."
                    ),
                },
                status=200,
            )

        # Keep the existing response keys and result fields.
        return JsonResponse(
            {
                "success": True,
                "location": location,
                "center": {
                    "latitude": latitude,
                    "longitude": longitude,
                },
                "results": results[:50],
            },
            status=200,
        )

    except requests.RequestException as e:
        print("HEALTHCARE SEARCH NETWORK ERROR:", repr(e))

        return JsonResponse(
            {
                "success": False,
                "error": (
                    "The location or healthcare search service is "
                    "temporarily unavailable. Please try again."
                ),
            },
            status=502,
        )

    except Exception as e:
        print("NEXACURE HEALTHCARE SEARCH ERROR:", repr(e))

        return JsonResponse(
            {
                "success": False,
                "error": (
                    "Unable to search nearby healthcare facilities. "
                    "Please try again."
                ),
            },
            status=502,
        )


# =========================================================
# AI DISEASE PREDICTION
# =========================================================

@csrf_exempt
def predict_disease_view(request):

    if request.method != "POST":
        return JsonResponse(
            {
                "success": False,
                "error": "Only POST requests are allowed.",
            },
            status=405,
        )

    try:
        body = json.loads(request.body or b"{}")

        symptoms = body.get("symptoms", "")

        if not isinstance(symptoms, str):
            return JsonResponse(
                {
                    "success": False,
                    "error": "Symptoms must be provided as text.",
                },
                status=400,
            )

        symptoms = symptoms.strip()

        if not symptoms:
            return JsonResponse(
                {
                    "success": False,
                    "error": "Please provide symptoms.",
                },
                status=400,
            )

        result = predict_disease(symptoms)

        return JsonResponse(
            {
                "success": True,
                "symptoms": symptoms,
                "prediction": result["disease"],
                "model_accuracy": result["model_accuracy"],
                "top_predictions": result["top_predictions"],
                "disclaimer": (
                    "This is an AI-generated prediction, not a medical "
                    "diagnosis. Consult a qualified healthcare professional."
                ),
            },
            status=200,
        )

    except (json.JSONDecodeError, UnicodeDecodeError):
        return JsonResponse(
            {
                "success": False,
                "error": "Invalid request data.",
            },
            status=400,
        )

    except Exception as e:
        print("DISEASE PREDICTION ERROR:", repr(e))

        return JsonResponse(
            {
                "success": False,
                "error": "Disease prediction failed.",
                "details": str(e),
            },
            status=500,
        )
