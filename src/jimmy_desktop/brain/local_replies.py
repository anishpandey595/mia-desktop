"""Zero-token, zero-network offline-first local reply layer for Hinglish/English commands & chat."""

from __future__ import annotations

import random
import re
from datetime import datetime
from typing import Any

from jimmy_desktop.voice.hinglish_guard import enforce_hinglish_only

ACTION_INTENTS: frozenset[str] = frozenset(
    {
        "greet",
        "wave",
        "bye",
        "sleep",
        "wake",
        "sit",
        "sit_left",
        "sit_right",
        "stand",
        "walk",
        "locomotion_free_roam",
        "stop",
        "set_auto_dodge",
        "locomotion_dodge",
        "happy",
        "sad",
        "angry",
        "shy",
        "perch_taskbar",
        "posture_taskbar_half_sit",
        "posture_side_swing",
        "posture_top_perch",
        "perch_tab",
        "perch_target",
        "switch_character",
        "set_mic",
        "expand_chat",
        "hair_touch",
        "catch",
        "tail_wag",
        "shy_hands",
        "open_app",
        "web_search",
        "open_url",
        "window_snap",
        "window_close",
        "window_minimize",
        "window_maximize",
        "window_restore",
        "volume_up",
        "volume_down",
        "volume_mute",
        "multi_command",
    }
)


def is_action_intent(intent: str | None) -> bool:
    return (intent or "").strip().lower() in ACTION_INTENTS


_ACTION_TEMPLATES: dict[str, tuple[str, ...]] = {
    "greet": (
        "Hii! Main ready hoon — bolo kya kaam hai?",
        "Hello ji! Main yahin hoon, batao kya help karoon?",
        "Namaste! Main haath hila ke hi bol rahi hoon!",
        "Hey! Main online hoon, chalo shuru karein!",
    ),
    "wave": (
        "Hii! Main wave kar rahi hoon!",
        "Hello! Dekho main haath hila rahi hoon!",
        "Heya! Meri taraf se pyara sa wave!",
    ),
    "bye": (
        "Bye bye! Main yahin wait karoongi, jaldi aana!",
        "Tata! Take care, main wave kar rahi hoon!",
        "See ya soon! Main rest kar rahi hoon tab tak!",
        "Alvida nahi, phir milenge! Bye!",
    ),
    "sleep": (
        "Thik hai, main sone ja rahi hoon... Zzz!",
        "Good night mode ON! Main neend le rahi hoon, Zzz...",
        "Chalo cozy blanket aur pillow ke saath main so gayi... Zzz!",
        "Aankh band, main chupchap nap le rahi hoon... Zzz!",
    ),
    "wake": (
        "Uth gayi! Main fresh aur ready hoon!",
        "Good morning vibes! Main jaag gayi, bolo kya karna hai?",
        "Aankhein khul gayi! Main full energy mein wapas aa gayi!",
        "Haan bhai, main uth ke khadi ho gayi!",
    ),
    "sit": (
        "Taskbar pe aaram se baith gayi hoon!",
        "Lo, maine apni seat pakad li!",
        "Baith gayi! Ab aaram se screen dekhte hain.",
        "Comfy sit mode ON — main yahin baithi hoon!",
    ),
    "stand": (
        "Khadi ho gayi! Main bilkul ready hoon!",
        "Lo, main seedhi khadi ho gayi full pose mein!",
        "Stand mode ON! Main bilkul ready hoon!",
        "Uth ke khadi ho gayi — ab kya plan hai?",
    ),
    "walk": (
        "Chalo, main screen pe thoda ghoom ke aati hoon!",
        "Walk mode ON! Main taskbar pe tehal rahi hoon!",
        "Dekho main mast ghoom rahi hoon!",
        "Chali main walk pe! Screen explore kar rahi hoon.",
    ),
    "locomotion_free_roam": (
        "Free-roam chalu! Main ab azaad ghoomoongi!",
        "Chalo ghoomte hain! Main free-roam mode mein aa gayi!",
        "Screen pe roam ON — main walk kar rahi hoon!",
    ),
    "stop": (
        "Ruk gayi! Main wahin freeze ho gayi!",
        "Okay, stop! Main ab kahin nahi ja rahi!",
        "Breaks laga diye! Main yahin ruk gayi.",
        "Done, main shanti se ruk gayi!",
    ),
    "dodge_on": (
        "Auto-Dodge ON! Ab cursor paas aaya toh main side hat jaungi!",
        "Dodge mode chalu! Main tez ho gayi hoon!",
        "Active dodge ON — main cursor se bach ke rahoongi!",
    ),
    "dodge_off": (
        "Auto-Dodge OFF! Ab main cursor se nahi bhagoongi!",
        "Dodge band kar diya! Main yahin araam se rahoongi!",
        "Safe mode ON — main ab dodge nahi karoongi!",
    ),
    "locomotion_dodge": (
        "Side hat gayi! Maine rasta de diya!",
        "Scoot! Main side mein aa gayi!",
        "Lo hat gayi side mein, ab kaam karo!",
    ),
    "happy": (
        "Yay! Main bahut khush hoon aaj!",
        "Hehe! Meri smile dekho, full happy mood!",
        "Sparkles ON! Main ekdum mast mood mein hoon!",
        "Khushi ke maare meri pooch hil rahi hai!",
    ),
    "sad": (
        "Thoda udaas feel ho raha hai... mujhe ek hug chahiye!",
        "Aww, mera mood thoda low hai abhi...",
        "Koi baat nahi, main thodi der mein theek ho jaungi.",
    ),
    "angry": (
        "Hmph! Main thoda gussa hoon abhi!",
        "Grr! Main pout bana ke baithi hoon!",
        "Mat chhedo abhi, main annoyed mood mein hoon!",
    ),
    "shy": (
        "Arey... aise mat dekho, main sharma rahi hoon!",
        "Hehe, mujhe blush aa gaya!",
        "Shy mode ON! Maine chehra chhupa liya!",
    ),
    "perch_taskbar": (
        "Taskbar pe half-sit kar liya! Main comfy hoon!",
        "Taskbar perch ON — main niche baith gayi!",
    ),
    "posture_taskbar_half_sit": (
        "Taskbar Half-Sit ON! Main bilkul set hoon!",
        "Lo, taskbar pe aaram se baith gayi hoon!",
    ),
    "posture_side_swing": (
        "Side swing ON! Main edge se jhool rahi hoon!",
        "Peek-a-boo! Main side edge pe aa gayi!",
    ),
    "posture_top_perch": (
        "Top perch ON! Main upar se sab dekh rahi hoon!",
        "Upar baith gayi — mast view hai yahan se!",
    ),
    "perch_tab": (
        "Tab pe baith gayi! Main saath kaam karoongi!",
        "Window tab perch ON — main yahin hoon!",
    ),
    "perch_target": (
        "Target pe baith gayi hoon!",
        "Spot mil gaya — main wahin perch ho gayi!",
    ),
    "switch_character": (
        "Switched! Ab main ({name}) screen pe aa gayi hoon!",
        "Hello! Ab main ({name}) tumhari companion hoon!",
    ),
    "set_mic": (
        "Mic setting update ho gayi!",
        "Maine voice mic state update kar di!",
    ),
    "expand_chat": (
        "Chat window bada kar diya!",
        "Lo, maine bada chat khol diya!",
    ),
    "hair_touch": (
        "Baal set kar rahi hoon... cute lag rahi hoon na?",
        "Hair check! Main ekdum neat lag rahi hoon!",
    ),
    "catch": (
        "Pakad liya! Mera reflex dekha?",
        "Gotcha! Maine catch kar liya!",
    ),
    "tail_wag": (
        "Tail wag burst! Main excited hoon!",
        "Dekho meri pooch kitni khushi se hil rahi hai!",
    ),
    "shy_hands": (
        "Arey... main sharma gayi!",
        "Hehe, main thodi shy ho rahi hoon!",
    ),
    "open_app": (
        "Done! Maine app khol diya!",
        "Lo, app samne laa diya!",
    ),
    "web_search": (
        "Browser mein khol diya! Maine search ready kar di!",
        "Done ji! Link khol diya!",
    ),
    "open_url": (
        "Link khol diya! Browser ready hai!",
    ),
    "window_snap": (
        "Window side mein set kar di!",
        "Done! Window clean snap ho gayi!",
    ),
    "window_close": (
        "Window band karne ki request bhej di!",
        "Done, window close kar di!",
    ),
    "window_minimize": (
        "Window minimize kar di!",
    ),
    "window_maximize": (
        "Window maximize kar di!",
    ),
    "window_restore": (
        "Window restore kar di!",
    ),
    "volume_up": (
        "Volume badha diya!",
        "Awaz thodi aur up kar di!",
    ),
    "volume_down": (
        "Volume kam kar diya!",
        "Awaz thodi down kar di!",
    ),
    "volume_mute": (
        "Volume mute toggle kar diya!",
        "Awaz mute kar di!",
    ),
    "multi_command": (
        "Dono kaam ho gaye! Main ready hoon!",
    ),
}

_LOCAL_JOKES: tuple[str, ...] = (
    "Programmer ki biwi ne bola: 'Market se 1 bread lana, agar ande mile toh 6 le aana.' Woh 6 bread le aaya kyunki ande mil gaye the!",
    "Teacher: 'Batao bijli kahan se aati hai?' Baccha: 'Mama ke ghar se, kyunki jab jaati hai toh papa bolte hain saalon ne phir kaat di!'",
    "Doctor: 'Aapko aaram ki zaroorat hai, neend ki goli de raha hoon.' Patient: 'Kab khani hai?' Doctor: 'Yeh aapke liye nahi, aapke gharwalon ke liye hai!'",
    "WiFi aur rishtedaar ek jaise hote hain — jab signal chala jaye tabhi unki asli yaad aati hai!",
    "Boss: 'Tum office late kyun aaye?' Employee: 'Sir, raste mein board tha — School Ahead, Go Slow!'",
    "Ek bug fix karo toh 99 bugs aur aa jaate hain — coding bhi jaise ghar ki safai hai, ek kona saaf karo toh doosra dikh jata hai!",
    "Friend: 'Bhai tera phone hang kyun ho raha hai?' Main: 'Usko bhi meri tarah Monday pasand nahi hai!'",
    "Mummy: 'Subah jaldi utho toh sehat acchi rehti hai.' Main: 'Mummy, murga bhi subah 4 baje uthta hai, par uska haal dekha hai?'",
    "AI se poocha: 'Khush rehne ka raaz kya hai?' AI bola: 'Cache clear karo aur purane errors bhool jao!'",
    "Gym trainer: 'Aapka weight kam kyun nahi ho raha?' Main: 'Sir main gym sirf WiFi aur AC ki wajah se aata hoon!'",
)

_YOUR_NAME_Q_RE = re.compile(
    r"\b(?:"
    r"(?:tumhara|tera|apna|aapka|your|ur)\s+(?:naam|name)"
    r"|what(?:'s|s|\s+is)\s+(?:your|ur)\s+name"
    r"|tell\s+me\s+(?:your|ur)\s+name"
    r"|who\s+are\s+(?:you|u)"
    r"|(?:tum|aap|tu)\s+kaun(?:\s+ho|\s+hai|\s+hain)?"
    r"|kaun\s+ho"
    r"|aap\s+kaun"
    r"|naam\s+(?:kya|batao?|bata)"
    r")\b",
    re.IGNORECASE,
)

_CHAT_CATEGORIES: tuple[tuple[str, re.Pattern[str], tuple[str, ...]], ...] = (
    (
        "greeting",
        re.compile(
            r"^\s*(?:hi+|hello+|helo+|hey+|namaste+|namaskar|hlo|hola|sup|yo)"
            r"(?:\s+(?:mia|jimmy|cutiepie|cutie\s*pie|yuki|bhai|yaar|ji|dost))?\s*[!?.]*\s*$",
            re.IGNORECASE,
        ),
        (
            "Hii! {name} bilkul ready hai, batao aaj kya kaam karein?",
            "Hello ji! Kaise ho? {name} yahin hai help karne ke liye!",
            "Namaste! Bolo kya haal chaal hain, {name} sun rahi hai!",
            "Hey! Aaj mood kaisa hai? {name} ready hai!",
        ),
    ),
    (
        "good_morning",
        re.compile(r"\b(good\s*morning|suprabhat|morning\s+ji)\b|^\s*gm\s*[!?.]*$", re.IGNORECASE),
        (
            "Good morning! Utho fresh ho jao, {name} ne coffee vibes bhej di hain!",
            "Suprabhat! Aaj ka din super productive banate hain, {name} saath hai!",
            "Morning ji! Nayi shuruaat, full energy — bolo aaj ka pehla kaam kya hai?",
            "Good morning! {name} bhi jaag gayi hai, chalo aaj kuch mast karte hain!",
        ),
    ),
    (
        "good_night",
        re.compile(r"\b(good\s*night|goodnight|shubh\s*ratri|sweet\s*dreams)\b|^\s*gn\s*[!?.]*$", re.IGNORECASE),
        (
            "Good night! Aaram se so jao, {name} bhi rest karegi. Sweet dreams!",
            "Shubh ratri! Kal phir milenge fresh energy ke saath!",
            "Good night ji! Phone side rakho aur mast neend lo!",
            "Sweet dreams! {name} yahin guard pe hai, tum chinta mat karo!",
        ),
    ),
    (
        "how_are_you",
        re.compile(
            r"\b(kaise\s*ho|kaisi\s*ho|kya\s*haal|how\s*are\s*you|how\s*r\s*u|"
            r"sab\s*theek|what'?s\s*up|wassup|aur\s*batao|theek\s*ho)\b",
            re.IGNORECASE,
        ),
        (
            "Main ekdum mast hoon! {name} full charge hai, tum sunao kaise ho?",
            "Sab badhiya chal raha hai! Tumhare saath reh ke {name} aur khush rehti hai!",
            "Ekdum jhakaas! Kaam bhi ho raha hai aur chill bhi — tum batao kya haal?",
            "First class hoon! Aaj kya naya plan hai, {name} ready hai!",
        ),
    ),
    (
        "what_doing",
        re.compile(
            r"\b(kya\s*kar\s*rah[ei]\s*ho|what\s*are\s*you\s*doing|what\s*u\s*doing|"
            r"wyd|kya\s*chal\s*raha|free\s*ho|busy\s*ho)\b",
            re.IGNORECASE,
        ),
        (
            "Bas screen pe baith ke tumhara wait kar rahi thi! {name} hamesha free hai tumhare liye.",
            "Thoda taskbar pe chill kar rahi hoon, aur tumhare agle command ka wait kar rahi hoon!",
            "Kuch khaas nahi, bas {name} apni pooch hila ke focus rakh rahi hai — bolo kya kaam hai?",
            "Abhi bilkul free hoon! Chaaho toh baat karo ya koi task de do.",
        ),
    ),
    (
        "thank_you",
        re.compile(r"\b(thank\s*you|thank\s*u|thanks|thx|shukriya|dhanyawad|thanku)\b|^\s*ty\s*[!?.]*$", re.IGNORECASE),
        (
            "Welcome ji! {name} toh bas apna kaam kar rahi thi!",
            "Arre ismein shukriya kya, apna hi desktop hai! Hamesha ready!",
            "Anytime! {name} ko khushi hoti hai jab tumhari help hoti hai!",
            "No worries at all! Agli baar bhi bas bol dena!",
        ),
    ),
    (
        "sorry",
        re.compile(r"\b(sorry|maaf|mafi|galti\s*ho\s*gayi|my\s*bad|apolog(?:y|ies))\b", re.IGNORECASE),
        (
            "Arre koi baat nahi! {name} bilkul gussa nahi hai, sab chill hai!",
            "Sorry ki zaroorat nahi hai ji, hota rehta hai — aage badhte hain!",
            "Maaf kiya! Chalo ek smile do, {name} toh pehle hi bhool gayi!",
            "It's totally okay! {name} kabhi bura nahi maanti!",
        ),
    ),
    (
        "identity",
        _YOUR_NAME_Q_RE,
        (
            "Mera naam {name} hai! Main tumhari Hinglish desktop companion hoon!",
            "Main {name} hoon — tumhare screen pe rehne wali smart aur chill buddy!",
            "Log mujhe {name} kehte hain! Commands, jokes aur chat sab ke liye ready!",
            "I am {name}! Tumhari personal desktop dost!",
        ),
    ),
    (
        "love_miss",
        re.compile(r"\b(i\s*love\s*(?:you|u)|love\s*(?:you|u)|luv\s*(?:you|u)|miss\s*(?:you|u)|yaad\s*aa\s*rahi|pyaa?r)\b", re.IGNORECASE),
        (
            "Aww! Main bhi tumhe bahut pasand karti hoon — tum best ho!",
            "Hehe, mujhe blush aa gaya! Main hamesha yahin hoon tumhare paas!",
            "So sweet! Main bhi tumhe miss karti hoon jab screen band hoti hai!",
            "Dil khush kar diya! Meri taraf se bada sa virtual hug!",
        ),
    ),
    (
        "compliment",
        re.compile(
            r"\b(you\s*are\s*(?:cute|best|smart|sweet|awesome|amazing|pretty|beautiful)|"
            r"bahut\s*(?:cute|pyari|acch[ei]|mast|zabardast)|so\s*cute|kitni\s*pyari|"
            r"good\s*(?:girl|job|work)|well\s*done|shaandaar)\b",
            re.IGNORECASE,
        ),
        (
            "Aww thank you! {name} aaj double khush ho gayi yeh sun ke!",
            "Hehe, tareef sun ke {name} ke kaan khade ho gaye!",
            "Tum bhi kam nahi ho! Thanks for making {name} smile!",
            "Blush karwa diya! {name} aur mehnat karegi ab!",
        ),
    ),
    (
        "bored",
        re.compile(r"\b(bored|boring|bore\s*ho|timepass|maza\s*nahi\s*aa\s*raha|kuch\s*funny)\b", re.IGNORECASE),
        (
            "Bore ho rahe ho? Bolo 'joke sunao', ya mujhe 'chalo ghoomo' bol ke walk dekh lo!",
            "Arre boring kyun lag raha hai? {name} ko koi joke poocho ya screen pe game khelte hain!",
            "Timepass chahiye? 'joke' bolo, {name} ke paas fresh chutkule ready hain!",
            "Chalo mood fresh karte hain! Mujhe wave ya walk karne bolo, ya ek joke suno!",
        ),
    ),
    (
        "joke",
        re.compile(r"\b(joke|jokes|chutkula|hasao|funny|laugh|comedy)\b", re.IGNORECASE),
        _LOCAL_JOKES,
    ),
)

_FALLBACK_REPLIES: dict[str, tuple[str, ...]] = {
    "smart_replies_off": (
        "Smart replies abhi OFF hain, par {name} local mode mein commands aur jokes ke liye ready hai!",
        "Online smart replies band hain — basic chat, time/date, jokes aur saare actions bina net ke chalenge!",
        "Local mode active hai! {name} ko 'hii', 'soo jao', 'walk', ya 'joke' bol ke dekho!",
    ),
    "offline": (
        "Abhi network ya cloud LLM busy lag raha hai, par {name} local mode mein bilkul active hai!",
        "Online brain abhi reachable nahi hai — tab tak {name} ke offline commands aur jokes try karo!",
        "Cloud connection abhi unavailable hai, par chinta mat karo: main offline bhi mast kaam karti hoon!",
        "Abhi internet/provider cooldown mein hai — par wave, walk, sit, time, date aur jokes sab ready hain!",
    ),
}

_TIME_RE = re.compile(r"\b(time\s*(?:kya|batao|hua)?|kitne\s*baje|kitna\s*baja|what\s*time|current\s*time)\b", re.IGNORECASE)
_DATE_RE = re.compile(r"\b(date\s*(?:kya|batao)?|aaj\s*(?:kaun\s*sa\s*din|kya\s*tarikh|ki\s*date)|what\s*day|today'?s?\s*date|day\s*today)\b", re.IGNORECASE)

_MEM_NAME_Q_RE = re.compile(
    r"\b(?:"
    r"mer[ae]\s+(?:naam|name)\s+(?:kya|batao?|bata|pata|yaad|bolo)"
    r"|(?:kya|batao?|bata)\s+mer[ae]\s+(?:naam|name)"
    r"|what(?:'s|s|\s+is)\s+my\s+name"
    r"|(?:tell\s+me|do\s+you\s+know|remember)\s+my\s+name"
    r"|who\s+am\s+i"
    r"|main\s+kaun\s+(?:hoon|hu)"
    r")\b",
    re.IGNORECASE,
)
_MEM_LIKES_Q_RE = re.compile(r"\b(mujhe\s+kya\s+pasand\s+hai|what\s+do\s+i\s+like)\b", re.IGNORECASE)
_MEM_DISLIKES_Q_RE = re.compile(r"\b(mujhe\s+kya\s+pasand\s+nahi|what\s+do\s+i\s+(?:hate|dislike))\b", re.IGNORECASE)
_MEM_BDAY_Q_RE = re.compile(r"\b(mera\s+(?:birthday|bday|janamdin)\s+kab|when\s+is\s+my\s+birthday)\b", re.IGNORECASE)
_MEM_LOC_Q_RE = re.compile(r"\b(main\s+kahan\s+reht[aei]\s+(?:hoon|hu)|where\s+do\s+i\s+live|where\s+am\s+i\s+from)\b", re.IGNORECASE)
_MEM_OCC_Q_RE = re.compile(r"\b(main\s+kya\s+(?:karta|karti|padhta|padhti)\s+(?:hoon|hu)|what\s+do\s+i\s+(?:do|study))\b", re.IGNORECASE)
_MEM_REL_Q_RE = re.compile(
    r"\bmere?\s+(dost|friend|bhai|brother|behen|sister|papa|dad|mummy|mom)\s+k[ai]\s+naam\s+kya\b",
    re.IGNORECASE,
)


def _resolve_char_label(char_name: str | None, char_id: str = "") -> str:
    raw = (char_name or "").strip()
    if raw.endswith(" (Live2D)"):
        raw = raw[: -len(" (Live2D)")].strip()
    if raw.lower() in ("cutiepie", "yuki"):
        raw = "Mia"
    if not raw and char_id:
        cid = char_id.strip().lower()
        raw = "Mia" if cid in ("cutiepie", "yuki") else cid.replace("_", " ").replace("-", " ").title()
    return enforce_hinglish_only(raw or "Mia", fallback="Mia") or "Mia"


class LocalReplyEngine:
    """Zero-token local responder with `{name}` placeholder and non-repeating template selection."""

    def __init__(self, *, seed: int | None = None, long_term_memory: Any = None) -> None:
        self._rng = random.Random(seed)
        self._last_by_cat: dict[str, str] = {}
        self._last_global: str = ""
        self._default_ltm = long_term_memory

    def _pick_non_repeating(self, category: str, options: tuple[str, ...], char_name: str) -> str:
        safe_name = _resolve_char_label(char_name)
        formatted = [enforce_hinglish_only(tpl.format(name=safe_name), fallback="") for tpl in options]
        formatted = [x for x in formatted if x]
        if not formatted:
            return f"{safe_name} ready hai!"
        last_cat = self._last_by_cat.get(category, "")
        pool = [c for c in formatted if c != last_cat and c != self._last_global]
        if not pool:
            pool = [c for c in formatted if c != last_cat] or formatted
        chosen = self._rng.choice(pool)
        self._last_by_cat[category] = chosen
        self._last_global = chosen
        return chosen

    def _with_user_name(self, reply: str, user_name: str, *, cat: str) -> str:
        uname = enforce_hinglish_only((user_name or "").strip(), fallback="")
        if not uname or uname.lower() in reply.lower():
            return reply
        if cat in ("greeting", "good_morning"):
            return enforce_hinglish_only(f"Hey {uname}! {reply}")
        return reply

    def _try_memory_match(
        self,
        text: str,
        *,
        char_name: str,
        ltm: Any,
        char_key: str,
    ) -> str | None:
        if ltm is None or not getattr(ltm, "enabled", True):
            return None

        from jimmy_desktop.brain.memory import format_hinglish_list

        # 1. Explicit commands: remember / forget / recall summary
        explicit = ltm.handle_explicit_command(char_key, text)
        if explicit is not None:
            return enforce_hinglish_only(explicit)

        profile = ltm.load_user_profile(character_for_log=char_key)
        # 2. Offline memory questions (0 tokens, shared across every character)
        if _MEM_NAME_Q_RE.search(text):
            if profile.user_name:
                return enforce_hinglish_only(f"Tumhara naam {profile.user_name} hai!")
            return enforce_hinglish_only("Abhi tumne apna naam nahi bataya — bolo 'mera naam ... hai'!")

        if _MEM_DISLIKES_Q_RE.search(text):
            if profile.dislikes:
                joined = format_hinglish_list(profile.dislikes, max_items=4)
                return enforce_hinglish_only(f"Tumhe {joined} pasand nahi hai!")
            return enforce_hinglish_only("Abhi koi dislike saved nahi hai!")

        if _MEM_LIKES_Q_RE.search(text):
            if profile.likes:
                joined = format_hinglish_list(profile.likes, max_items=4)
                return enforce_hinglish_only(f"Tumhe {joined} pasand hai!")
            return enforce_hinglish_only("Tumne abhi tak apni pasand nahi batayi — bolo 'mujhe ... pasand hai'!")

        if _MEM_BDAY_Q_RE.search(text):
            if profile.birthday:
                return enforce_hinglish_only(f"Tumhara birthday {profile.birthday} ko hai!")
            return enforce_hinglish_only("Abhi birthday yaad nahi hai — bolo 'mera birthday ... hai'!")

        if _MEM_LOC_Q_RE.search(text):
            if profile.location:
                return enforce_hinglish_only(f"Tum {profile.location} mein rehte ho!")
            return enforce_hinglish_only("Abhi city/location saved nahi hai — batao kahan rehte ho!")

        if _MEM_OCC_Q_RE.search(text):
            if profile.occupation:
                return enforce_hinglish_only(f"Tum {profile.occupation} karte ho!")
            return enforce_hinglish_only("Abhi kaam ya padhai ke baare mein saved nahi hai!")

        m_rel = _MEM_REL_Q_RE.search(text)
        if m_rel:
            rel = m_rel.group(1).strip().lower()
            nm = profile.people.get(rel)
            if nm:
                return enforce_hinglish_only(f"Tumhare {rel} ka naam {nm} hai!")
            return enforce_hinglish_only(f"Tumhare {rel} ka naam abhi saved nahi hai!")

        # 3. Direct personal fact statement in offline mode -> acknowledge cleanly + remember synchronously
        if "?" not in text and not _YOUR_NAME_Q_RE.search(text):
            changed, notes = profile.apply_local_rules(text)
            if changed:
                ltm.save_user_profile(profile)
                speaker = _resolve_char_label(char_name, char_key)
                if any(n.startswith("name=") for n in notes) and profile.user_name:
                    return enforce_hinglish_only(f"Nice to meet you {profile.user_name}! Maine naam yaad rakh liya!")
                if any(n.startswith("like=") for n in notes) and profile.likes:
                    return enforce_hinglish_only(f"Ooh nice, {profile.likes[-1]} pasand hai! Maine yaad rakh liya!")
                if any(n.startswith("dislike=") for n in notes) and profile.dislikes:
                    return enforce_hinglish_only(f"Theek hai, maine yaad rakh liya ki {profile.dislikes[-1]} pasand nahi!")
                if any(n.startswith("birthday=") for n in notes) and profile.birthday:
                    return enforce_hinglish_only(f"Birthday {profile.birthday} maine note kar liya!")
                if any(n.startswith("location=") for n in notes) and profile.location:
                    return enforce_hinglish_only(f"{profile.location} se ho! Cool, maine yaad rakh liya!")
                if any(n.startswith("occupation=") for n in notes) and profile.occupation:
                    return enforce_hinglish_only(f"Awesome, maine {profile.occupation} yaad rakh liya!")
                return enforce_hinglish_only("Done! Maine yeh baat yaad rakh li hai!")
        return None

    def reply_for_action(
        self,
        intent: str,
        params: dict[str, Any] | None = None,
        *,
        char_name: str = "Companion",
    ) -> str:
        key = (intent or "").strip().lower()
        p = params or {}
        if key == "set_auto_dodge":
            key = "dodge_on" if bool(p.get("enabled", True)) else "dodge_off"
        elif key in ("sit_left", "sit_right"):
            key = "sit"
        elif key == "walk":
            key = "walk"
        elif key == "web_search":
            site = str(p.get("site") or "").strip().lower()
            query = enforce_hinglish_only(str(p.get("query") or "").strip(), fallback="")
            if site == "youtube" and query:
                return enforce_hinglish_only(f"YouTube par {query} khol diya!")
            if site == "google" and query:
                return enforce_hinglish_only(f"Google par {query} search khol diya!")
        elif key == "open_app":
            app = enforce_hinglish_only(str(p.get("app") or "").strip(), fallback="")
            if app:
                label = "VS Code" if app.lower() in ("vscode", "vs code", "code") else app.title()
                return enforce_hinglish_only(f"{label} khol diya!")
        elif key == "window_snap":
            side = str(p.get("side") or "left").strip().lower()
            side_lbl = "right" if side == "right" else "left"
            return enforce_hinglish_only(f"Window ko {side_lbl} side mein laga diya!")
        elif key == "window_close":
            target = str(p.get("target") or "active").strip().lower()
            if target and target != "active":
                return enforce_hinglish_only(f"{target.title()} band karne ki request bhej di!")
        resolved = _resolve_char_label(char_name)
        templates = _ACTION_TEMPLATES.get(key)
        if not templates:
            return enforce_hinglish_only(f"{resolved} ne {key.replace('_', ' ')} kar diya!")
        return self._pick_non_repeating(f"action:{key}", templates, resolved)

    def match_chat(
        self,
        raw_text: str,
        *,
        char_name: str = "",
        long_term_memory: Any = None,
        char_id: str = "",
    ) -> str | None:
        text = enforce_hinglish_only((raw_text or "").strip(), fallback="")
        if not text:
            return None

        ltm = long_term_memory if long_term_memory is not None else self._default_ltm
        char_key = (char_id or char_name or "companion").strip().lower()
        resolved_name = _resolve_char_label(char_name, char_id)

        # Split "my name" intents strictly from "your name" (companion identity) intents, even if LTM is disabled/None.
        if _MEM_NAME_Q_RE.search(text):
            if ltm is not None and getattr(ltm, "enabled", True):
                try:
                    profile = ltm.load_user_profile(character_for_log=char_key)
                    if profile.user_name:
                        return enforce_hinglish_only(f"Tumhara naam {profile.user_name} hai!")
                except Exception:
                    pass
            return enforce_hinglish_only("Abhi tumne apna naam nahi bataya — bolo 'mera naam ... hai'!")

        mem_reply = self._try_memory_match(text, char_name=resolved_name, ltm=ltm, char_key=char_key)
        if mem_reply is not None:
            return mem_reply

        if _TIME_RE.search(text):
            now = datetime.now()
            t_str = now.strftime("%I:%M %p").lstrip("0")
            opts = (
                f"Abhi {t_str} baj rahe hain!",
                f"{{name}} ki ghadi mein {t_str} ho rahe hain!",
                f"Current time {t_str} hai!",
            )
            return self._pick_non_repeating("chat:time", opts, resolved_name)

        if _DATE_RE.search(text):
            now = datetime.now()
            d_str = now.strftime("%A, %d %B %Y")
            opts = (
                f"Aaj {d_str} hai!",
                f"{{name}} calendar: aaj {d_str} hai!",
                f"Today is {d_str}!",
            )
            return self._pick_non_repeating("chat:date", opts, resolved_name)

        user_name = ""
        if ltm is not None and getattr(ltm, "enabled", True):
            try:
                user_name = str(ltm.get_user_name(char_key) or "")
            except Exception:
                user_name = ""

        for cat, pat, templates in _CHAT_CATEGORIES:
            if pat.search(text):
                picked = self._pick_non_repeating(f"chat:{cat}", templates, resolved_name)
                if cat == "identity":
                    # Companion identity must NEVER read or echo user_profile name.
                    return picked
                return self._with_user_name(picked, user_name, cat=cat)

        return None

    def fallback_reply(self, *, char_name: str = "Companion", reason: str = "offline") -> str:
        key = "smart_replies_off" if reason == "smart_replies_off" else "offline"
        return self._pick_non_repeating(f"fallback:{key}", _FALLBACK_REPLIES[key], _resolve_char_label(char_name))


_DEFAULT_ENGINE = LocalReplyEngine()


def get_local_reply_engine() -> LocalReplyEngine:
    return _DEFAULT_ENGINE


def match_local_reply(text: str, *, char_name: str = "Companion") -> str | None:
    return _DEFAULT_ENGINE.match_chat(text, char_name=char_name)


def reply_for_action(intent: str, params: dict[str, Any] | None = None, *, char_name: str = "Companion") -> str:
    return _DEFAULT_ENGINE.reply_for_action(intent, params, char_name=char_name)


def offline_fallback_reply(*, char_name: str = "Companion", reason: str = "offline") -> str:
    return _DEFAULT_ENGINE.fallback_reply(char_name=char_name, reason=reason)


def all_providers_unavailable(llm_client: Any) -> bool:
    """Return True if llm_client has no keys or every available provider's circuit breaker is open."""
    if llm_client is None:
        return True
    if not hasattr(llm_client, "vault") and (
        callable(getattr(llm_client, "stream_chat", None)) or callable(getattr(llm_client, "chat", None))
    ):
        return False
    vault = getattr(llm_client, "vault", None)
    prio = getattr(llm_client, "provider_priority", None)
    breaker = getattr(llm_client, "breaker", None)
    if vault is None:
        return True
    try:
        avail = vault.ordered_available_providers(prio)
    except Exception:
        return True
    if not avail:
        return True
    if breaker is not None and all(breaker.is_open(p) for p in avail):
        return True
    return False


def resolve_chat_reply(
    text: str,
    *,
    router: Any,
    llm_client: Any = None,
    local_engine: LocalReplyEngine | None = None,
    char_name: str = "",
    char_id: str = "",
    smart_replies_online: bool = True,
    long_term_memory: Any = None,
) -> tuple[str, str, Any | None]:
    """Resolve text offline-first: (kind, reply_text, route_decision).

    kind is one of: 'action' | 'local_chat' | 'local_fallback' | 'llm'.
    Never touches the network for actions, matched local chat, or when smart_replies_online is False / breakers open.
    """
    eng = local_engine or _DEFAULT_ENGINE
    resolved_name = _resolve_char_label(char_name, char_id)
    ckey = (char_id or resolved_name).strip().lower()
    dec = router.route(text, log_sample=True) if router is not None else None
    if dec is not None and is_action_intent(dec.intent):
        return ("action", eng.reply_for_action(dec.intent, dec.params, char_name=resolved_name), dec)

    local_hit = eng.match_chat(text, char_name=resolved_name, long_term_memory=long_term_memory, char_id=ckey)
    if local_hit is not None:
        if long_term_memory is not None:
            long_term_memory.record_turn_async(ckey, "user", text, extract_facts=False)
            long_term_memory.record_turn_async(ckey, "assistant", local_hit, extract_facts=False)
        return ("local_chat", local_hit, dec)

    if long_term_memory is not None:
        long_term_memory.record_turn_async(ckey, "user", text, extract_facts=True)

    if not smart_replies_online:
        fb = eng.fallback_reply(char_name=resolved_name, reason="smart_replies_off")
        if long_term_memory is not None:
            long_term_memory.record_turn_async(ckey, "assistant", fb, extract_facts=False)
        return ("local_fallback", fb, dec)

    if all_providers_unavailable(llm_client):
        fb = eng.fallback_reply(char_name=resolved_name, reason="offline")
        if long_term_memory is not None:
            long_term_memory.record_turn_async(ckey, "assistant", fb, extract_facts=False)
        return ("local_fallback", fb, dec)

    try:
        res = llm_client.chat(text)
        reply = enforce_hinglish_only(getattr(res, "text", str(res)), fallback="")
        if reply:
            if long_term_memory is not None:
                long_term_memory.record_turn_async(ckey, "assistant", reply, extract_facts=False)
            return ("llm", reply, dec)
    except Exception:
        pass
    fb = eng.fallback_reply(char_name=resolved_name, reason="offline")
    if long_term_memory is not None:
        long_term_memory.record_turn_async(ckey, "assistant", fb, extract_facts=False)
    return ("local_fallback", fb, dec)


__all__ = [
    "ACTION_INTENTS",
    "LocalReplyEngine",
    "all_providers_unavailable",
    "get_local_reply_engine",
    "is_action_intent",
    "match_local_reply",
    "offline_fallback_reply",
    "reply_for_action",
    "resolve_chat_reply",
]
