from django.urls import path

from .views import (
    PrescriptionUploadView,
    RegisterView,
    LoginView,
    chatbot,
    support_info,
    healthcare_search,
    predict_disease_view,
)


urlpatterns = [
    path(
        "upload/",
        PrescriptionUploadView.as_view(),
        name="prescription-upload",
    ),

    path(
        "register/",
        RegisterView.as_view(),
        name="register",
    ),

    path(
        "login/",
        LoginView.as_view(),
        name="login",
    ),

    path(
        "chatbot/",
        chatbot,
        name="chatbot",
    ),

    path(
        "support/",
        support_info,
        name="support",
    ),

    path(
        "healthcare-search/",
        healthcare_search,
        name="healthcare-search",
    ),

    path(
        "predict-disease/",
        predict_disease_view,
        name="predict-disease",
    ),
]