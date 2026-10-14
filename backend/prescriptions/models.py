from django.db import models


class Medicine(models.Model):
    medicine_name = models.CharField(max_length=255)
    composition = models.TextField(blank=True, null=True)
    uses = models.TextField(blank=True, null=True)
    side_effects = models.TextField(blank=True, null=True)
    image_url = models.URLField(blank=True, null=True)

    def __str__(self):
        return self.medicine_name