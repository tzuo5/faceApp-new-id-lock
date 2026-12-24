from facefusion.types import Locales

LOCALES : Locales =\
{
	'en':
	{
		'help':
		{
			'model': 'choose the model responsible for enhancing the face',
			'blend': 'blend the enhanced into the previous face',
			'weight': 'specify the degree of weight applied to the face',
			'texture_strength': 're-inject original skin texture into the enhanced face to avoid the plastic look, enables native 4K/8K detail',
			'color_match': 'match the lighting and color statistics of the enhanced face to the original face',
			'mask_feather': 'feather the edge of the enhancement mask for seamless blending into the frame'
		},
		'uis':
		{
			'blend_slider': 'FACE ENHANCER BLEND',
			'model_dropdown': 'FACE ENHANCER MODEL',
			'weight_slider': 'FACE ENHANCER WEIGHT',
			'texture_strength_slider': 'FACE ENHANCER TEXTURE STRENGTH',
			'color_match_slider': 'FACE ENHANCER COLOR MATCH',
			'mask_feather_slider': 'FACE ENHANCER MASK FEATHER'
		}
	}
}
