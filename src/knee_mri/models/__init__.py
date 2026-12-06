"""Các thành phần model: student, teacher, SAM và bộ sinh báo cáo."""

from knee_mri.models.heads import (
    ClassifierHead,
    ClassifierModule,
    ContrastiveProjector,
    KDProjector,
    MetadataEncoder,
    StudyAttentionMILHead,
    build_classifier,
    make_metadata_vector,
)
from knee_mri.models.report_generator import GemmaReportGenerator, rule_based_report
from knee_mri.models.sam_masker import SamMaskGenerator
from knee_mri.models.student import Backbone25DStudent, StudentModel, ViT3DStudent, build_student
from knee_mri.models.teachers import (
    Dino3DTeacher,
    GemmaGuidanceEncoder,
    GuidanceEncoder,
    TextGuidanceEncoder,
    build_guidance_encoder,
)

__all__ = [
    "Backbone25DStudent",
    "ClassifierHead",
    "ClassifierModule",
    "ContrastiveProjector",
    "Dino3DTeacher",
    "GemmaGuidanceEncoder",
    "GemmaReportGenerator",
    "GuidanceEncoder",
    "KDProjector",
    "MetadataEncoder",
    "SamMaskGenerator",
    "StudentModel",
    "StudyAttentionMILHead",
    "TextGuidanceEncoder",
    "ViT3DStudent",
    "build_classifier",
    "build_guidance_encoder",
    "build_student",
    "make_metadata_vector",
    "rule_based_report",
]
