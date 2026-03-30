import logging
import os
import azure.functions as func
from azure.identity import DefaultAzureCredential
from azure.storage.blob import BlobServiceClient
from azure.mgmt.appcontainers import ContainerAppsAPIClient

app = func.FunctionApp()

# Configuration - set these in Application Settings
STORAGE_ACCOUNT_NAME = os.environ.get("STORAGE_ACCOUNT_NAME")
CONTAINER_NAME = os.environ.get("BLOB_CONTAINER_NAME")
SUBSCRIPTION_ID = os.environ.get("AZURE_SUBSCRIPTION_ID")
RESOURCE_GROUP = os.environ.get("RESOURCE_GROUP")
CONTAINER_APP_JOB_NAME = os.environ.get("CONTAINER_APP_JOB_NAME")


@app.timer_trigger(schedule="0 0 * * * *", arg_name="timer", run_on_startup=False)
def check_images_and_trigger_job(timer: func.TimerRequest) -> None:
    """
    Timer-triggered function that runs every hour.
    Checks if bird-images container has more than 100 images,
    and triggers the <your-container-app-job-name> job if so.
    """
    logging.info("Bird image check function started.")

    if timer.past_due:
        logging.info("The timer is past due.")

    try:
        # Use DefaultAzureCredential for RBAC authentication
        credential = DefaultAzureCredential()

        # Count images in the blob container
        image_count = count_images_in_container(credential)
        logging.info(f"Found {image_count} images in container '{CONTAINER_NAME}'.")

        # Trigger job if more than 100 images
        if image_count > 100:
            logging.info(f"Image count ({image_count}) exceeds 100. Triggering job...")
            trigger_container_app_job(credential)
            logging.info("Job triggered successfully.")
        else:
            logging.info(f"Image count ({image_count}) does not exceed 100. No action taken.")

    except Exception as e:
        logging.error(f"Error in check_images_and_trigger_job: {str(e)}")
        raise


def count_images_in_container(credential: DefaultAzureCredential) -> int:
    """
    Counts the number of image files in the blob container.
    """
    account_url = f"https://{STORAGE_ACCOUNT_NAME}.blob.core.windows.net"
    blob_service_client = BlobServiceClient(account_url, credential=credential)
    container_client = blob_service_client.get_container_client(CONTAINER_NAME)

    # Image file extensions to count
    image_extensions = (".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp")

    image_count = 0
    for blob in container_client.list_blobs():
        if blob.name.lower().endswith(image_extensions):
            image_count += 1
            # Early exit optimization: if we've found more than 100, no need to count further
            if image_count > 100:
                break

    return image_count


def trigger_container_app_job(credential: DefaultAzureCredential) -> None:
    """
    Triggers the Container Apps Job using Azure Management SDK.
    """
    if not SUBSCRIPTION_ID:
        raise ValueError("AZURE_SUBSCRIPTION_ID environment variable is not set.")
    if not RESOURCE_GROUP:
        raise ValueError("RESOURCE_GROUP environment variable is not set.")

    # Create Container Apps API client
    client = ContainerAppsAPIClient(credential, SUBSCRIPTION_ID)

    # Start the job execution
    client.jobs.begin_start(
        resource_group_name=RESOURCE_GROUP,
        job_name=CONTAINER_APP_JOB_NAME
    ).result()

    logging.info(f"Successfully triggered job '{CONTAINER_APP_JOB_NAME}'.")
