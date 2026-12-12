from .celery_app import celery_app
from .processing_jobs import execute_processing_job


@celery_app.task(name="app.process_document")
def process_document_task(job_id: str) -> dict:
    return execute_processing_job(job_id)
