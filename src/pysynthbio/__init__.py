# read version from installed package
from importlib.metadata import version

__version__ = version("pysynthbio")


# populate package namespace
from .call_model_api import (
    predict_query as predict_query,
)
from .get_example_query import (
    get_example_query as get_example_query,
)
from .http_client import (
    AuthenticationError as AuthenticationError,
)
from .http_client import (
    NotFoundError as NotFoundError,
)
from .http_client import (
    SynthesizeAPIError as SynthesizeAPIError,
)
from .http_client import (
    ValidationError as ValidationError,
)
from .http_client import (
    configure as configure,
)
from .key_handlers import (
    clear_synthesize_token as clear_synthesize_token,
)
from .key_handlers import (
    has_synthesize_token as has_synthesize_token,
)
from .key_handlers import (
    load_synthesize_token_from_keyring as load_synthesize_token_from_keyring,
)
from .key_handlers import (
    set_synthesize_token as set_synthesize_token,
)
from .list_models import (
    list_models as list_models,
)
from .trial_design import Arm as Arm
from .trial_design import Endpoint as Endpoint
from .trial_design import Treatment as Treatment
from .trial_design import Trial as Trial
from .trial_design import TrialDesignError as TrialDesignError
from .trial_design import TrialReview as TrialReview
from .trial_design import TrialReviewError as TrialReviewError
from .trial_design import TrialSet as TrialSet
from .trial_design import TrialSetResult as TrialSetResult
from .trial_design import trial_vocabulary as trial_vocabulary
from .trials import TrialResult as TrialResult
from .trials import load_trial as load_trial
from .trials import load_trial_result as load_trial_result
from .verdict import TrialRunError as TrialRunError
from .verdict import TrialTimeoutError as TrialTimeoutError
from .verdict import VerdictAPIError as VerdictAPIError
from .verdict import VerdictClient as VerdictClient
