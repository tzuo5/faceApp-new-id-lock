from facefusion.types import Locales

LOCALES : Locales =\
{
	'en':
	{
		'help':
		{
			'model': 'choose the model responsible for swapping the face',
			'pixel_boost': 'choose the pixel boost resolution for the face swapper',
			'weight': 'specify the degree of weight applied to the face',
			'temporal_consistency': 'stabilize landmarks, masks and swapped output across video frames with optical flow and temporal smoothing',
			'identity_lock': 'anchor the target identity embedding to the start of the face track to prevent identity drift'
		},
		'uis':
		{
			'model_dropdown': 'FACE SWAPPER MODEL',
			'pixel_boost_dropdown': 'FACE SWAPPER PIXEL BOOST',
			'weight_slider': 'FACE SWAPPER WEIGHT',
			'temporal_consistency_slider': 'FACE SWAPPER TEMPORAL CONSISTENCY',
			'identity_lock_slider': 'FACE SWAPPER IDENTITY LOCK'
		}
	}
}
