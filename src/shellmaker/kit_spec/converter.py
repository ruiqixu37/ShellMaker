"""
Converts text style prompts to kit specifications.
"""

from typing import Dict, List, Optional
import json


class TextToKitSpec:
    """Converts text style prompts into kit specifications."""
    
    # Predefined style templates
    STYLE_TEMPLATES = {
        "modern": {
            "window_type": "large_glass",
            "door_type": "minimalist",
            "material": "concrete_glass",
            "color_palette": ["white", "gray", "black"],
            "window_ratio": 0.4,
            "frame_style": "thin_metal"
        },
        "classical": {
            "window_type": "traditional_frame",
            "door_type": "wooden_panel",
            "material": "brick_stone",
            "color_palette": ["beige", "brown", "cream"],
            "window_ratio": 0.25,
            "frame_style": "ornate_wood"
        },
        "industrial": {
            "window_type": "steel_frame",
            "door_type": "metal_sliding",
            "material": "metal_concrete",
            "color_palette": ["gray", "rust", "black"],
            "window_ratio": 0.35,
            "frame_style": "exposed_metal"
        },
        "contemporary": {
            "window_type": "mixed_size",
            "door_type": "glass_panel",
            "material": "mixed_materials",
            "color_palette": ["white", "wood", "gray"],
            "window_ratio": 0.3,
            "frame_style": "clean_lines"
        }
    }
    
    def __init__(self):
        """Initialize the converter with style templates."""
        self.templates = self.STYLE_TEMPLATES.copy()
    
    def convert(self, text_prompt: str) -> Dict:
        """
        Convert a text style prompt into a kit specification.
        
        Args:
            text_prompt: Natural language description of desired style
            
        Returns:
            Dictionary containing kit specification
        """
        # Parse the text prompt
        detected_style = self._detect_style(text_prompt)
        keywords = self._extract_keywords(text_prompt)
        
        # Start with base template
        if detected_style in self.templates:
            kit_spec = self.templates[detected_style].copy()
        else:
            kit_spec = self._create_default_spec()
        
        # Apply keyword-based modifications
        kit_spec = self._apply_keywords(kit_spec, keywords)
        
        # Add metadata
        kit_spec["style_name"] = detected_style
        kit_spec["original_prompt"] = text_prompt
        kit_spec["keywords"] = keywords
        
        return kit_spec
    
    def _detect_style(self, text: str) -> str:
        """Detect the primary architectural style from text."""
        text_lower = text.lower()
        
        # Check for style keywords
        if any(word in text_lower for word in ["modern", "minimalist"]):
            return "modern"
        elif any(word in text_lower for word in ["classical", "traditional", "historic"]):
            return "classical"
        elif any(word in text_lower for word in ["industrial", "warehouse", "factory"]):
            return "industrial"
        elif any(word in text_lower for word in ["contemporary", "current", "trendy"]):
            return "contemporary"
        
        return "modern"  # Default style
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract relevant keywords from the text prompt."""
        keywords = []
        text_lower = text.lower()
        
        # Material keywords
        materials = ["brick", "concrete", "glass", "wood", "metal", "stone"]
        for material in materials:
            if material in text_lower:
                keywords.append(material)
        
        # Feature keywords
        features = ["large windows", "small windows", "balcony", "terrace", "ornate", "simple"]
        for feature in features:
            if feature in text_lower:
                keywords.append(feature)
        
        # Color keywords
        colors = ["white", "black", "gray", "brown", "beige", "red", "blue"]
        for color in colors:
            if color in text_lower:
                keywords.append(color)
        
        return keywords
    
    def _apply_keywords(self, kit_spec: Dict, keywords: List[str]) -> Dict:
        """Apply keyword-based modifications to the kit specification."""
        spec = kit_spec.copy()
        
        # Adjust window ratio based on keywords
        if "large windows" in keywords:
            spec["window_ratio"] = min(0.5, spec.get("window_ratio", 0.3) + 0.1)
        elif "small windows" in keywords:
            spec["window_ratio"] = max(0.15, spec.get("window_ratio", 0.3) - 0.1)
        
        # Adjust materials based on keywords
        material_keywords = [k for k in keywords if k in ["brick", "concrete", "glass", "wood", "metal", "stone"]]
        if material_keywords:
            spec["primary_material"] = material_keywords[0]
        
        # Adjust color palette based on keywords
        color_keywords = [k for k in keywords if k in ["white", "black", "gray", "brown", "beige", "red", "blue"]]
        if color_keywords:
            current_palette = spec.get("color_palette", [])
            spec["color_palette"] = list(set(current_palette + color_keywords))
        
        return spec
    
    def _create_default_spec(self) -> Dict:
        """Create a default kit specification."""
        return {
            "window_type": "standard",
            "door_type": "standard",
            "material": "default",
            "color_palette": ["white", "gray"],
            "window_ratio": 0.3,
            "frame_style": "standard"
        }
    
    def add_custom_template(self, name: str, template: Dict):
        """
        Add a custom style template.
        
        Args:
            name: Name of the style template
            template: Dictionary containing style parameters
        """
        self.templates[name] = template
