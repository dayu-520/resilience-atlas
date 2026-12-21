from fastapi import APIRouter

from .admin import router as admin_router
from .auth import router as auth_router
from .datasets import router as datasets_router
from .literature import router as literature_router
from .projects import router as projects_router
from .review import router as review_router
from .workspaces import router as workspaces_router

api_router = APIRouter()
api_router.include_router(auth_router)
api_router.include_router(admin_router)
api_router.include_router(workspaces_router)
api_router.include_router(projects_router)
api_router.include_router(datasets_router)
api_router.include_router(literature_router)
api_router.include_router(review_router)
