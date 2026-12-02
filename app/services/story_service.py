from __future__ import annotations

import asyncio
import functools
import json
import os
import random
import re
import time
from google import genai
from google.genai import types

from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional
from fastapi import HTTPException

# Load local .env before reading settings. This is safe on Render too:
# Render environment variables already exist, and load_dotenv will not override them.
try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    # python-dotenv is optional in production. If it is not installed, the
    # direct os.getenv fallback in StoryService.__init__ still works for
    # already-exported environment variables.
    pass

from app.core.config import settings
from app.domain.constants import STORY_COMPANIONS, SUBSCRIPTION_TIERS, SUPPORTED_LANGUAGES
from app.models.story import GenerateStoryRequest
from app.models.subscription import SubscriptionResponse
from app.repositories.story_repository import StoryRepository
from app.repositories.story_world_repository import StoryWorldRepository
from app.utils.story_text import postprocess_story_pages
from app.services import story_quality as _quality
from app.services import story_v8 as _v8mod


OPENING_SEED_FAMILIES = [
    {
        "family": "sleepy_forest_path",
        "en": "{childName} lived near the edge of a sleepy forest, where a mossy path curled between soft ferns and quiet trees.",
        "es": "Al borde del bosque tranquilo detrás de la casa de {childName}, una pequeña linterna empezó a brillar junto a un sendero cubierto de musgo.",
        "fr": "À l’orée de la forêt endormie derrière la maison de {childName}, une petite lanterne se mit à briller près d’un sentier moussu.",
        "it": "Ai margini del bosco addormentato dietro casa di {childName}, una piccola lanterna cominciò a brillare accanto a un sentiero di muschio.",
        "de": "Am Rand des schläfrigen Waldes hinter {childName}s Zuhause begann neben einem moosigen Pfad eine kleine Laterne zu leuchten.",
    },
    {
        "family": "lantern_treehouse",
        "en": "{childName} loved spending evenings inside a warm treehouse lit by tiny lanterns, where the wooden walls creaked softly in the breeze.",
        "es": "Dentro de una casita en un árbol iluminada por farolillos cálidos, {childName} encontró un pequeño cartel de madera que señalaba hacia las estrellas.",
        "fr": "Dans une cabane perchée toute chaude, éclairée par de petites lanternes, {childName} trouva un panneau de bois qui indiquait les étoiles.",
        "it": "Dentro una casetta sull’albero illuminata da piccole lanterne calde, {childName} trovò un cartello di legno che indicava le stelle.",
        "de": "In einem warmen Baumhaus voller kleiner Laternen fand {childName} ein hölzernes Schild, das zu den Sternen zeigte.",
    },
    {
        "family": "hidden_garden_gate",
        "en": "{childName} loved helping in the little garden beside home, where every flower seemed to have its own secret.",
        "es": "Más allá de la verja tranquila del jardín, {childName} entró en un lugar iluminado por la luna donde cada flor parecía a punto de susurrar hola.",
        "fr": "Au-delà du petit portail du jardin, {childName} entra dans un lieu baigné de lune où chaque fleur semblait prête à murmurer bonsoir.",
        "it": "Oltre il cancelletto silenzioso del giardino, {childName} entrò in un luogo illuminato dalla luna dove ogni fiore sembrava pronto a salutare piano.",
        "de": "Hinter dem stillen Gartentor trat {childName} in einen mondhellen Ort, an dem jede Blume leise Hallo sagen wollte.",
    },
    {
        "family": "cloud_island",
        "en": "{childName} spent many evenings watching soft clouds drift above the rooftops, imagining little islands hidden in the sky.",
        "es": "En una suave isla de nubes sobre los tejados, {childName} vio un puente plateado que se curvaba despacio hacia la noche.",
        "fr": "Sur une douce île de nuages au-dessus des toits, {childName} aperçut un pont argenté qui s’arrondissait dans la nuit.",
        "it": "Su una morbida isola di nuvole sopra i tetti, {childName} vide un ponte d’argento che curvava piano nella notte.",
        "de": "Auf einer weichen Wolkeninsel über den Dächern entdeckte {childName} eine silberne Brücke, die sich sanft in die Nacht bog.",
    },
    {
        "family": "moonlit_library",
        "en": "{childName} loved listening to stories in a quiet moonlit library, where the books rested on warm wooden shelves like sleepy friends.",
        "es": "En una biblioteca tranquila iluminada por la luna, donde los libros parecían respirar despacito, {childName} vio que un cuento se abría solo.",
        "fr": "Dans une bibliothèque calme éclairée par la lune, où les livres semblaient respirer tout doucement, {childName} vit un album s’ouvrir tout seul.",
        "it": "In una biblioteca silenziosa illuminata dalla luna, dove i libri sembravano respirare piano, {childName} vide un libro aprirsi da solo.",
        "de": "In einer stillen Mondlicht-Bibliothek, in der die Bücher leise zu atmen schienen, sah {childName}, wie sich ein Geschichtenbuch von selbst öffnete.",
    },
    {
        "family": "seaside_cave",
        "en": "{childName} lived near a cosy little cave beside the calm sea, where the waves hummed softly against the shore each evening.",
        "es": "Dentro de una pequeña cueva acogedora junto al mar en calma, {childName} oyó cómo las olas tarareaban una nana.",
        "fr": "Dans une petite grotte douillette au bord de la mer calme, {childName} entendit les vagues fredonner une berceuse.",
        "it": "Dentro una piccola grotta accogliente vicino al mare calmo, {childName} sentì le onde canticchiare una ninna nanna.",
        "de": "In einer gemütlichen kleinen Höhle am ruhigen Meer hörte {childName}, wie die Wellen ein Schlaflied summten.",
    },
    {
        "family": "sleepy_castle_hall",
        "en": "{childName} lived in a sleepy castle with long quiet hallways, where glowing pictures watched kindly from the walls.",
        "es": "Por un pasillo de castillo adormecido, lleno de cuadros brillantes, {childName} encontró una puerta dorada entreabierta.",
        "fr": "Dans un couloir de château endormi bordé de tableaux lumineux, {childName} trouva une porte dorée entrouverte.",
        "it": "Lungo un corridoio di castello addormentato, pieno di quadri luminosi, {childName} trovò una porta dorata socchiusa.",
        "de": "In einem schläfrigen Schlossflur voller leuchtender Bilder fand {childName} eine goldene Tür, die einen Spalt offen stand.",
    },
    {
        "family": "glowing_attic",
        "en": "{childName} often wondered what was hidden in the little attic above the stairs, where dusty boxes and old stories waited quietly.",
        "es": "En el pequeño desván sobre las escaleras, {childName} descubrió un mapa antiguo que brillaba suavemente sobre las tablas del suelo.",
        "fr": "Dans le petit grenier au-dessus de l’escalier, {childName} découvrit une vieille carte qui brillait doucement sur le plancher.",
        "it": "Nella piccola soffitta sopra le scale, {childName} scoprì una vecchia mappa che brillava piano sulle assi del pavimento.",
        "de": "Auf dem kleinen Dachboden über der Treppe entdeckte {childName} eine alte Karte, die sanft auf den Dielen leuchtete.",
    },
    {
        "family": "snowy_village",
        "en": "{childName} lived in a tiny snowy village tucked beneath the stars, where warm windows glowed on cosy winter evenings.",
        "es": "En una pequeña aldea nevada bajo las estrellas, {childName} vio ventanas cálidas que parpadeaban como ojos amables.",
        "fr": "Dans un minuscule village enneigé blotti sous les étoiles, {childName} vit des fenêtres chaudes cligner comme des yeux gentils.",
        "it": "In un piccolo villaggio innevato sotto le stelle, {childName} vide finestre calde lampeggiare come occhi gentili.",
        "de": "In einem winzigen verschneiten Dorf unter den Sternen sah {childName} warme Fenster wie freundliche Augen blinzeln.",
    },
    {
        "family": "river_of_stars",
        "en": "{childName} lived beside a slow river that reflected every star, where the water moved as gently as a bedtime song.",
        "es": "Junto a un río lento que reflejaba todas las estrellas, {childName} encontró un barquito de papel esperando en la orilla.",
        "fr": "Au bord d’une rivière lente qui reflétait toutes les étoiles, {childName} trouva un petit bateau de papier qui attendait sur la rive.",
        "it": "Accanto a un fiume lento che rifletteva tutte le stelle, {childName} trovò una barchetta di carta in attesa sulla riva.",
        "de": "Neben einem langsamen Fluss, der jeden Stern spiegelte, fand {childName} ein kleines Papierboot am Ufer warten.",
    },
    {
        "family": "meadow_clock",
        "en": "{childName} loved walking through a quiet meadow where the grass shone silver and bluebells nodded softly in the evening breeze.",
        "es": "En un prado tranquilo donde la hierba brillaba plateada, {childName} vio un diminuto reloj haciendo tic-tac dentro de una campanilla azul.",
        "fr": "Dans une prairie calme où l’herbe brillait d’argent, {childName} remarqua une minuscule horloge qui tic-taquait dans une jacinthe des bois.",
        "it": "In un prato silenzioso dove l’erba brillava d’argento, {childName} notò un minuscolo orologio che ticchettava dentro una campanula blu.",
        "de": "Auf einer stillen Wiese, auf der das Gras silbern schimmerte, bemerkte {childName} eine winzige Uhr, die in einer Glockenblume tickte.",
    },
    {
        "family": "pillow_harbour",
        "en": "{childName} built a tiny harbour from pillows and blankets, where pretend boats rested safely before bedtime.",
        "es": "En un pequeño puerto hecho de almohadas y mantas, {childName} encontró una barquita lunar balanceándose junto a la cama.",
        "fr": "Dans un petit port fait d’oreillers et de couvertures, {childName} trouva une barque de lune qui flottait près du lit.",
        "it": "In un piccolo porto fatto di cuscini e coperte, {childName} trovò una barchetta di luna che dondolava accanto al letto.",
        "de": "In einem kleinen Hafen aus Kissen und Decken fand {childName} ein Mondboot, das neben dem Bett schaukelte.",
    },
    {
        "family": "amazon_treehouse",
        "en": "{childName} lived high in a rainforest treehouse wrapped in green leaves and warm lantern light, where colourful birds greeted each morning.",
        "es": "En lo alto de una casita en un árbol de la selva, rodeada de hojas verdes y farolillos cálidos, {childName} oyó a una mariposa dorada tocar suavemente la barandilla de madera.",
        "fr": "Très haut dans une cabane de forêt tropicale entourée de feuilles vertes et de petites lanternes, {childName} entendit un papillon doré tapoter doucement la rambarde de bois.",
        "it": "In alto, in una casa sull’albero nella foresta tropicale, tra foglie verdi e piccole lanterne calde, {childName} sentì una farfalla dorata bussare piano alla ringhiera di legno.",
        "de": "Hoch oben in einem Regenwald-Baumhaus zwischen grünen Blättern und warmem Laternenlicht hörte {childName}, wie ein goldener Schmetterling leise an das Holzgeländer klopfte.",
    },
    {
        "family": "nile_river_boat",
        "en": "{childName} travelled with family on a quiet little boat drifting along a wide moonlit river, where the water shimmered softly beneath the stars.",
        "es": "En una barquita tranquila que avanzaba por un río ancho iluminado por la luna, {childName} vio unos juncos antiguos inclinarse como si señalaran el camino.",
        "fr": "Sur une petite barque tranquille qui glissait sur un large fleuve éclairé par la lune, {childName} vit de grands roseaux anciens se pencher comme s’ils montraient le chemin.",
        "it": "Su una piccola barca tranquilla che scivolava lungo un grande fiume illuminato dalla luna, {childName} vide antiche canne piegarsi come per indicare la strada.",
        "de": "Auf einem kleinen ruhigen Boot, das über einen breiten mondhellen Fluss glitt, sah {childName} alte Schilfhalme, die sich beugten, als wollten sie den Weg zeigen.",
    },
    {
        "family": "desert_caravan",
        "en": "{childName} travelled with a gentle desert caravan that rested under violet stars, where the sand felt cool and quiet at night.",
        "es": "Junto a una tranquila caravana del desierto que descansaba bajo estrellas violetas, {childName} encontró una piedra azul y fresca que zumbaba suavemente en la arena.",
        "fr": "Près d’une douce caravane du désert arrêtée sous des étoiles violettes, {childName} trouva un galet bleu et frais qui bourdonnait doucement dans le sable.",
        "it": "Accanto a una tranquilla carovana del deserto ferma sotto stelle violette, {childName} trovò un sassolino blu e fresco che vibrava piano nella sabbia.",
        "de": "Neben einer sanften Wüstenkarawane, die unter violetten Sternen ruhte, fand {childName} einen kühlen blauen Kiesel, der leise im Sand summte.",
    },
    {
        "family": "underwater_palace",
        "en": "{childName} lived in a glowing underwater palace where silver fish swam through archways and gentle lights shimmered through the water each evening.",
        "es": "En un palacio submarino brillante, donde peces plateados pasaban bajo los arcos, {childName} vio abrirse una puerta de perla sin hacer ruido.",
        "fr": "Dans un palais sous-marin lumineux où des poissons argentés passaient sous les arches, {childName} vit une porte de nacre s’ouvrir sans bruit.",
        "it": "In un palazzo sottomarino luminoso, dove pesci d’argento nuotavano tra gli archi, {childName} vide una porta di perla aprirsi senza rumore.",
        "de": "In einem leuchtenden Unterwasserpalast, in dem silberne Fische durch Bögen schwammen, sah {childName}, wie sich eine Perlentür lautlos öffnete.",
    },
    {
        "family": "pirate_harbour",
        "en": "{childName} lived in a peaceful pirate harbour where lanterns glowed on sleepy ships and sailors shared stories beneath the stars.",
        "es": "En un puerto pirata tranquilo, lleno de velas dormidas y faroles, {childName} descubrió una pequeña brújula que giraba hacia una isla secreta.",
        "fr": "Dans un port de pirates paisible, rempli de voiles endormies et de lanternes, {childName} découvrit une petite boussole qui tournait vers une île secrète.",
        "it": "In un porto di pirati tranquillo, pieno di vele addormentate e lanterne, {childName} scoprì una piccola bussola che girava verso un’isola segreta.",
        "de": "In einem friedlichen Piratenhafen voller schläfriger Segel und Laternen entdeckte {childName} einen kleinen Kompass, der zu einer geheimen Insel zeigte.",
    },
    {
        "family": "dragon_market",
        "en": "{childName} spent happy days in a cosy mountain market where gentle dragons warmed cups of cocoa and everyone knew one another by name.",
        "es": "En un mercado acogedor de montaña, donde unos dragones tranquilos calentaban tazas de cacao con pequeños soplidos, {childName} vio un puesto que brillaba más que los demás.",
        "fr": "Dans un marché douillet de montagne où de doux dragons réchauffaient des tasses de chocolat avec de petits souffles, {childName} remarqua une échoppe plus lumineuse que les autres.",
        "it": "In un accogliente mercato di montagna, dove draghi gentili scaldavano tazze di cacao con piccoli sbuffi, {childName} notò una bancarella più luminosa delle altre.",
        "de": "Auf einem gemütlichen Bergmarkt, wo sanfte Drachen mit kleinen Pustern Kakaotassen wärmten, bemerkte {childName} einen Stand, der heller leuchtete als alle anderen.",
    },
    {
        "family": "crystal_cavern",
        "en": "{childName} lived near a quiet crystal cavern, where the walls chimed softly whenever moonlight touched the stone.",
        "es": "En lo más profundo de una cueva tranquila de cristal, {childName} oyó cómo las paredes tintineaban suavemente mientras un camino de chispas azules aparecía en el suelo.",
        "fr": "Au fond d’une grotte de cristal silencieuse, {childName} entendit les parois tinter doucement tandis qu’un chemin d’étincelles bleues apparaissait au sol.",
        "it": "Nel profondo di una silenziosa caverna di cristallo, {childName} sentì le pareti tintinnare piano mentre una scia di scintille blu appariva sul pavimento.",
        "de": "Tief in einer stillen Kristallhöhle hörte {childName}, wie die Wände leise klangen, während eine Spur blauer Funken auf dem Boden erschien.",
    },
    {
        "family": "northern_lights_village",
        "en": "{childName} lived in a tiny village beneath the northern lights, where ribbons of colour danced gently across the sky.",
        "es": "En una pequeña aldea bajo la aurora boreal, {childName} vio cintas de colores bajar del cielo y señalar un sendero nevado.",
        "fr": "Dans un petit village sous les aurores boréales, {childName} vit des rubans de couleur descendre du ciel et montrer un sentier enneigé.",
        "it": "In un piccolo villaggio sotto l’aurora boreale, {childName} vide nastri di colore scendere dal cielo e indicare un sentiero innevato.",
        "de": "In einem kleinen Dorf unter dem Nordlicht sah {childName}, wie bunte Bänder vom Himmel herabglitten und auf einen verschneiten Pfad zeigten.",
    },
    {
        "family": "sky_train_station",
        "en": "{childName} lived near a little sky-train station floating between soft clouds, where gentle bells rang when the stars came out.",
        "es": "En una pequeña estación de trenes del cielo, flotando entre nubes suaves, {childName} encontró un billete dorado con el amanecer de mañana pintado encima.",
        "fr": "Dans une petite gare du ciel flottant entre de doux nuages, {childName} trouva un billet doré où était peint le lever du soleil du lendemain.",
        "it": "In una piccola stazione dei treni del cielo, sospesa tra nuvole morbide, {childName} trovò un biglietto dorato con dipinta l’alba del giorno dopo.",
        "de": "An einem kleinen Himmelsbahnhof zwischen weichen Wolken fand {childName} eine goldene Fahrkarte, auf die der Sonnenaufgang von morgen gemalt war.",
    },
    {
        "family": "jungle_waterfall",
        "en": "{childName} lived beside a gentle jungle waterfall where colourful birds greeted each morning and silver leaves danced in the moonlight.",
        "es": "Junto a una cascada tranquila de la selva que brillaba a la luz de la luna, {childName} descubrió una puerta redonda de piedra escondida detrás de hojas plateadas.",
        "fr": "Près d’une douce cascade de jungle qui brillait au clair de lune, {childName} aperçut une porte ronde en pierre cachée derrière des feuilles argentées.",
        "it": "Accanto a una tranquilla cascata nella giungla che brillava alla luce della luna, {childName} vide una porta rotonda di pietra nascosta dietro foglie d’argento.",
        "de": "Neben einem sanften Dschungelwasserfall, der im Mondlicht funkelte, entdeckte {childName} eine runde Steintür hinter silbernen Blättern.",
    },
    {
        "family": "hidden_dinosaur_valley",
        "en": "{childName} lived near a hidden valley where gentle dinosaurs slept among giant ferns and warm rain sparkled on broad green leaves.",
        "es": "En un valle escondido, donde dinosaurios tranquilos dormían entre helechos gigantes, {childName} vio una huella enorme llena de agua de lluvia brillante.",
        "fr": "Dans une vallée cachée où de doux dinosaures dormaient parmi des fougères géantes, {childName} vit une immense empreinte remplie d’eau de pluie lumineuse.",
        "it": "In una valle nascosta, dove dinosauri gentili dormivano tra felci giganti, {childName} vide un’enorme impronta piena di acqua piovana luminosa.",
        "de": "In einem versteckten Tal, in dem sanfte Dinosaurier zwischen riesigen Farnen schliefen, sah {childName} einen gewaltigen Fußabdruck voller leuchtendem Regenwasser.",
    },
    {
        "family": "ancient_observatory",
        "en": "{childName} lived near an ancient hilltop observatory, where a sleepy telescope watched the stars from a round stone tower.",
        "es": "En lo alto de un antiguo observatorio sobre una colina, {childName} vio cómo un telescopio adormecido se giraba solo hacia una estrella especialmente brillante.",
        "fr": "Au sommet d’un ancien observatoire perché sur une colline, {childName} vit un télescope endormi se tourner tout seul vers une étoile très brillante.",
        "it": "In cima a un antico osservatorio su una collina, {childName} vide un telescopio assonnato girarsi da solo verso una stella insolitamente luminosa.",
        "de": "Oben auf einer alten Sternwarte auf einem Hügel sah {childName}, wie sich ein schläfriges Teleskop von selbst zu einem ungewöhnlich hellen Stern drehte.",
    },
    {
        "family": "whale_island",
        "en": "{childName} lived on a tiny island shaped like a sleeping whale, where seashells lined the paths to a quiet lagoon.",
        "es": "En una pequeña isla con forma de ballena dormida, {childName} encontró conchas colocadas como una flecha que señalaba una laguna tranquila.",
        "fr": "Sur une petite île en forme de baleine endormie, {childName} trouva des coquillages disposés en flèche vers le lagon calme.",
        "it": "Su una piccola isola a forma di balena addormentata, {childName} trovò conchiglie disposte come una freccia verso la laguna tranquilla.",
        "de": "Auf einer kleinen Insel in Form eines schlafenden Wals fand {childName} Muscheln, die wie ein Pfeil zur stillen Lagune gelegt waren.",
    },
    {
        "family": "floating_cloud_city",
        "en": "{childName} lived in a quiet city floating above the clouds, where sky-ships drifted gently between shining towers.",
        "es": "En una ciudad tranquila que flotaba sobre las nubes, {childName} vio pequeñas ventanas encenderse como si despertaran mientras una campana suave sonaba por el cielo.",
        "fr": "Dans une ville calme flottant au-dessus des nuages, {childName} vit de petites fenêtres s’allumer comme si elles se réveillaient, tandis qu’une cloche douce sonnait dans le ciel.",
        "it": "In una città tranquilla che galleggiava sopra le nuvole, {childName} vide piccole finestre accendersi come se si svegliassero, mentre una campana dolce suonava nel cielo.",
        "de": "In einer stillen Stadt über den Wolken sah {childName}, wie kleine Fenster wach zu blinzeln begannen, während eine sanfte Glocke über den Himmel klang.",
    },
    {
        "family": "enchanted_hot_air_balloon",
        "en": "{childName} loved visiting a striped hot-air balloon that rested in a meadow of sleepy flowers, where the basket swayed gently in the breeze.",
        "es": "En un globo aerostático de rayas, posado en un prado de flores adormecidas, {childName} notó que la cesta tiraba suavemente hacia la luna.",
        "fr": "Dans une montgolfière rayée posée dans une prairie de fleurs endormies, {childName} sentit la nacelle tirer doucement vers la lune.",
        "it": "In una mongolfiera a righe appoggiata in un prato di fiori addormentati, {childName} sentì il cesto tirare piano verso la luna.",
        "de": "In einem gestreiften Heißluftballon, der auf einer Wiese schläfriger Blumen ruhte, spürte {childName}, wie der Korb sanft zum Mond zog.",
    },
    {
        "family": "glass_slipper_cafe",
        "en": "{childName} loved visiting the Glass Slipper Café, where warm cinnamon cakes cooled beside sparkling cups and the chairs politely tucked themselves in.",
        "es": "A {childName} le encantaba visitar el Café del Zapato de Cristal, donde los pasteles de canela se enfriaban junto a tazas brillantes y las sillas se colocaban solas con cuidado.",
        "fr": "{childName} adorait aller au Café du Soulier de Verre, où des gâteaux à la cannelle tiédaient près de tasses scintillantes et où les chaises se rangeaient toutes seules.",
        "it": "A {childName} piaceva visitare il Caffè della Scarpetta di Cristallo, dove dolci alla cannella si raffreddavano accanto a tazze scintillanti e le sedie si sistemavano da sole.",
        "de": "{childName} besuchte gern das Glasschuh-Café, wo warme Zimtküchlein neben funkelnden Tassen abkühlten und die Stühle sich höflich selbst zurechtrückten.",
    },
    {
        "family": "dragon_post_office",
        "en": "{childName} lived beside a tiny mountain post office where gentle dragons delivered moonlit letters tied with golden ribbon.",
        "es": "{childName} vivía junto a una pequeña oficina de correos en la montaña, donde unos dragones tranquilos repartían cartas iluminadas por la luna y atadas con cintas doradas.",
        "fr": "{childName} vivait près d’un minuscule bureau de poste de montagne, où de doux dragons livraient des lettres de lune nouées de rubans dorés.",
        "it": "{childName} viveva accanto a un piccolo ufficio postale di montagna, dove draghi gentili consegnavano lettere illuminate dalla luna e legate con nastri dorati.",
        "de": "{childName} wohnte neben einem winzigen Bergpostamt, wo sanfte Drachen mondhelle Briefe mit goldenen Bändern austrugen.",
    },
    {
        "family": "moon_bakery",
        "en": "{childName} visited a little moon bakery where crescent biscuits rested on silver trays and the ovens glowed like sleepy stars.",
        "es": "{childName} visitó una pequeña panadería de la luna, donde galletas con forma de media luna descansaban en bandejas plateadas y los hornos brillaban como estrellas adormecidas.",
        "fr": "{childName} entra dans une petite boulangerie de lune, où des biscuits en croissant reposaient sur des plateaux d’argent et où les fours luisaient comme des étoiles endormies.",
        "it": "{childName} visitò una piccola panetteria della luna, dove biscotti a mezzaluna riposavano su vassoi d’argento e i forni brillavano come stelle assonnate.",
        "de": "{childName} besuchte eine kleine Mondbäckerei, in der Mondsichelkekse auf silbernen Blechen lagen und die Öfen wie schläfrige Sterne leuchteten.",
    },
    {
        "family": "forest_school",
        "en": "{childName} went to a tiny woodland school where squirrels rang the bell with acorns and owls taught lessons beneath the quiet trees.",
        "es": "{childName} fue a una pequeña escuela del bosque, donde las ardillas tocaban la campana con bellotas y los búhos daban clase bajo los árboles tranquilos.",
        "fr": "{childName} allait dans une petite école de la forêt, où les écureuils sonnaient la cloche avec des glands et où les hiboux faisaient classe sous les arbres calmes.",
        "it": "{childName} andava in una piccola scuola del bosco, dove gli scoiattoli suonavano la campanella con le ghiande e i gufi facevano lezione sotto gli alberi tranquilli.",
        "de": "{childName} ging in eine kleine Waldschule, wo Eichhörnchen mit Eicheln die Glocke läuteten und Eulen unter stillen Bäumen unterrichteten.",
    },
    {
        "family": "toymaker_workshop",
        "en": "{childName} lived above a little toymaker’s workshop where wooden animals smiled whenever the lanterns were lit.",
        "es": "{childName} vivía sobre un pequeño taller de juguetes, donde los animales de madera sonreían cada vez que se encendían los farolillos.",
        "fr": "{childName} habitait au-dessus d’un petit atelier de jouets, où les animaux de bois souriaient dès que les lanternes s’allumaient.",
        "it": "{childName} viveva sopra una piccola bottega di giocattoli, dove gli animali di legno sorridevano ogni volta che si accendevano le lanterne.",
        "de": "{childName} wohnte über einer kleinen Spielzeugmacherwerkstatt, in der Holztiere lächelten, sobald die Laternen angezündet wurden.",
    },
    {
        "family": "star_painter_cottage",
        "en": "{childName} lived beside a small cottage where a gentle star painter coloured the evening sky with a silver brush.",
        "es": "{childName} vivía junto a una pequeña casita donde una pintora de estrellas coloreaba el cielo de la tarde con un pincel plateado.",
        "fr": "{childName} vivait près d’une petite maison où une douce peintre d’étoiles colorait le ciel du soir avec un pinceau d’argent.",
        "it": "{childName} viveva accanto a una casetta dove una gentile pittrice di stelle colorava il cielo della sera con un pennello d’argento.",
        "de": "{childName} wohnte neben einem kleinen Häuschen, in dem eine freundliche Sternenmalerin den Abendhimmel mit einem silbernen Pinsel färbte.",
    },
    {
        "family": "cloud_circus",
        "en": "{childName} saw a quiet cloud circus drifting above the rooftops, where soft drums whispered and acrobats balanced on moonbeams.",
        "es": "{childName} vio un circo tranquilo de nubes flotando sobre los tejados, donde unos tambores suaves susurraban y los acróbatas se equilibraban sobre rayos de luna.",
        "fr": "{childName} aperçut un cirque de nuages tout calme au-dessus des toits, où de doux tambours murmuraient et où les acrobates tenaient en équilibre sur des rayons de lune.",
        "it": "{childName} vide un tranquillo circo di nuvole sopra i tetti, dove tamburi leggeri sussurravano e gli acrobati camminavano sui raggi di luna.",
        "de": "{childName} sah einen stillen Wolkenzirkus über den Dächern treiben, wo leise Trommeln flüsterten und Akrobaten auf Mondstrahlen balancierten.",
    },
    {
        "family": "mermaid_library",
        "en": "{childName} discovered a hidden mermaid library beneath the calm waves, where shell books opened with a soft pearly glow.",
        "es": "{childName} descubrió una biblioteca de sirenas escondida bajo las olas tranquilas, donde los libros de concha se abrían con un brillo nacarado.",
        "fr": "{childName} découvrit une bibliothèque de sirènes cachée sous les vagues calmes, où les livres de coquillage s’ouvraient dans une douce lueur nacrée.",
        "it": "{childName} scoprì una biblioteca di sirene nascosta sotto le onde calme, dove libri di conchiglia si aprivano con un dolce bagliore di perla.",
        "de": "{childName} entdeckte unter den ruhigen Wellen eine versteckte Meerjungfrauen-Bibliothek, in der Muschelbücher in sanftem Perlglanz aufgingen.",
    },
    {
        "family": "rainbow_garden",
        "en": "{childName} found a rainbow garden behind a little gate, where every colour had its own gentle scent and the flowers hummed softly.",
        "es": "{childName} encontró un jardín arcoíris detrás de una pequeña verja, donde cada color tenía su propio aroma suave y las flores tarareaban despacio.",
        "fr": "{childName} trouva un jardin arc-en-ciel derrière un petit portail, où chaque couleur avait son doux parfum et où les fleurs fredonnaient tout bas.",
        "it": "{childName} trovò un giardino arcobaleno dietro un piccolo cancello, dove ogni colore aveva il suo profumo delicato e i fiori canticchiavano piano.",
        "de": "{childName} fand hinter einem kleinen Tor einen Regenbogengarten, in dem jede Farbe ihren eigenen sanften Duft hatte und die Blumen leise summten.",
    },
    {
        "family": "clockwork_greenhouse",
        "en": "{childName} visited a clockwork greenhouse where tiny brass watering cans marched carefully between sleepy moonflowers.",
        "es": "{childName} visitó un invernadero de relojería, donde pequeñas regaderas de latón caminaban con cuidado entre flores de luna adormecidas.",
        "fr": "{childName} visita une serre mécanique, où de petits arrosoirs de cuivre marchaient prudemment entre des fleurs de lune endormies.",
        "it": "{childName} visitò una serra a ingranaggi, dove piccoli annaffiatoi d’ottone camminavano con attenzione tra fiori di luna addormentati.",
        "de": "{childName} besuchte ein Uhrwerk-Gewächshaus, in dem winzige Messinggießkannen vorsichtig zwischen schläfrigen Mondblumen marschierten.",
    },
    {
        "family": "sleepy_puppet_theatre",
        "en": "{childName} helped at a tiny puppet theatre where velvet curtains opened only when the stars were ready to listen.",
        "es": "{childName} ayudaba en un pequeño teatro de marionetas, donde las cortinas de terciopelo solo se abrían cuando las estrellas estaban listas para escuchar.",
        "fr": "{childName} aidait dans un petit théâtre de marionnettes, où les rideaux de velours ne s’ouvraient que lorsque les étoiles étaient prêtes à écouter.",
        "it": "{childName} aiutava in un piccolo teatro di burattini, dove le tende di velluto si aprivano solo quando le stelle erano pronte ad ascoltare.",
        "de": "{childName} half in einem kleinen Puppentheater, in dem sich die Samtvorhänge erst öffneten, wenn die Sterne zum Zuhören bereit waren.",
    },
    {
        "family": "honeybee_palace",
        "en": "{childName} lived near a golden honeybee palace where tiny guards polished petals and every hallway smelled of warm honey.",
        "es": "{childName} vivía cerca de un palacio dorado de abejas, donde pequeños guardianes limpiaban pétalos y todos los pasillos olían a miel caliente.",
        "fr": "{childName} vivait près d’un palais doré d’abeilles, où de petits gardes polissaient les pétales et où chaque couloir sentait le miel tiède.",
        "it": "{childName} viveva vicino a un palazzo dorato delle api, dove piccole guardie lucidavano petali e ogni corridoio profumava di miele caldo.",
        "de": "{childName} wohnte nahe einem goldenen Honigbienenpalast, wo winzige Wachen Blütenblätter polierten und jeder Flur nach warmem Honig duftete.",
    },
    {
        "family": "dream_train_carriage",
        "en": "{childName} stepped into a quiet dream-train carriage where blue cushions lined the seats and the windows showed tomorrow’s sunrise.",
        "es": "{childName} entró en un tranquilo vagón del tren de los sueños, con cojines azules en los asientos y ventanas que mostraban el amanecer de mañana.",
        "fr": "{childName} monta dans un wagon calme du train des rêves, avec des coussins bleus sur les sièges et des fenêtres montrant le lever du soleil du lendemain.",
        "it": "{childName} salì su una tranquilla carrozza del treno dei sogni, con cuscini blu sui sedili e finestre che mostravano l’alba del giorno dopo.",
        "de": "{childName} stieg in einen stillen Traumzugwagen, in dem blaue Kissen auf den Sitzen lagen und die Fenster den Sonnenaufgang von morgen zeigten.",
    },
    {
        "family": "little_lighthouse_cafe",
        "en": "{childName} lived near a tiny lighthouse café where sailors drank cocoa and the lamp blinked kindly across the quiet sea.",
        "es": "{childName} vivía cerca de un pequeño café faro, donde los marineros tomaban cacao y la luz parpadeaba con cariño sobre el mar tranquilo.",
        "fr": "{childName} vivait près d’un minuscule café-phare, où les marins buvaient du chocolat chaud et où la lampe clignait doucement vers la mer calme.",
        "it": "{childName} viveva vicino a un piccolo caffè-faro, dove i marinai bevevano cacao e la lampada lampeggiava gentile sul mare tranquillo.",
        "de": "{childName} wohnte nahe einem winzigen Leuchtturm-Café, wo Seeleute Kakao tranken und die Lampe freundlich über das stille Meer blinkte.",
    },
    {
        "family": "dinosaur_kindergarten",
        "en": "{childName} visited a dinosaur kindergarten where baby dinosaurs practised tiny roars into soft moss pillows.",
        "es": "{childName} visitó una guardería de dinosaurios, donde los pequeños dinosaurios practicaban rugidos diminutos sobre cojines de musgo suave.",
        "fr": "{childName} visita une maternelle de dinosaures, où les bébés dinosaures s’exerçaient à pousser de tout petits rugissements dans des coussins de mousse.",
        "it": "{childName} visitò un asilo dei dinosauri, dove piccoli dinosauri provavano minuscoli ruggiti dentro cuscini di muschio morbido.",
        "de": "{childName} besuchte einen Dinosaurier-Kindergarten, in dem Babydinosaurier winzige Brüller in weiche Mooskissen übten.",
    },

    # Consistency 20261110: thin themes (dragons, dinosaurs, princess, young underwater).
    {
        "family": "dragon_nursery",
        "en": "{childName} helped at a tiny dragon nursery where baby dragons hiccuped warm little bubbles instead of fire.",
        "es": "{childName} ayudaba en una pequeña guardería de dragones, donde los dragones bebés hipaban burbujitas calientes en lugar de fuego.",
        "fr": "{childName} aidait dans une petite crèche de dragons, où les bébés dragons hoquetaient de petites bulles tièdes au lieu de flammes.",
        "it": "{childName} aiutava in un piccolo asilo dei draghi, dove i draghetti facevano il singhiozzo con bollicine tiepide invece del fuoco.",
        "de": "{childName} half in einer kleinen Drachenkrippe, in der Babydrachen statt Feuer warme kleine Blasen hicksten.",
    },
    {
        "family": "dragon_lighthouse",
        "en": "{childName} lived in a seaside town where a sleepy old dragon curled around the lighthouse and kept its lamp glowing all night.",
        "es": "{childName} vivía en un pueblo junto al mar, donde un viejo dragón dormilón se enroscaba alrededor del faro y mantenía su luz encendida toda la noche.",
        "fr": "{childName} vivait dans une petite ville au bord de la mer, où un vieux dragon endormi s’enroulait autour du phare et gardait sa lampe allumée toute la nuit.",
        "it": "{childName} viveva in un paese sul mare, dove un vecchio drago assonnato si arrotolava intorno al faro e teneva la sua luce accesa tutta la notte.",
        "de": "{childName} lebte in einer kleinen Stadt am Meer, wo sich ein verschlafener alter Drache um den Leuchtturm rollte und seine Lampe die ganze Nacht leuchten ließ.",
    },
    {
        "family": "dragon_bakery",
        "en": "{childName} helped at a hillside bakery where a gentle dragon baked the morning bread with one careful, toasty breath.",
        "es": "{childName} ayudaba en una panadería de la colina, donde un dragón amable horneaba el pan de la mañana con un soplido cuidadoso y calentito.",
        "fr": "{childName} aidait dans une boulangerie à flanc de colline, où un gentil dragon cuisait le pain du matin d’un souffle prudent et bien chaud.",
        "it": "{childName} aiutava in un forno sulla collina, dove un drago gentile cuoceva il pane del mattino con un soffio attento e caldo.",
        "de": "{childName} half in einer Bäckerei am Hügel, wo ein sanfter Drache das Morgenbrot mit einem vorsichtigen, warmen Hauch backte.",
    },
    {
        "family": "dragon_flying_school",
        "en": "{childName} lived beside a mountain flying school where young dragons practised take-offs by hopping off haystacks.",
        "es": "{childName} vivía junto a una escuela de vuelo en la montaña, donde los dragones jóvenes practicaban despegues saltando desde montones de heno.",
        "fr": "{childName} vivait à côté d’une école de vol dans la montagne, où les jeunes dragons s’entraînaient à décoller en sautant des meules de foin.",
        "it": "{childName} viveva accanto a una scuola di volo in montagna, dove i giovani draghi si allenavano a decollare saltando giù dai covoni di fieno.",
        "de": "{childName} wohnte neben einer Flugschule in den Bergen, wo junge Drachen das Abheben übten, indem sie von Heuhaufen hüpften.",
    },
    {
        "family": "dragon_cloud_stables",
        "en": "{childName} lived near the cloud stables, where gentle dragons rested on puffy clouds after a long day of carrying the wind.",
        "es": "{childName} vivía cerca de los establos de nubes, donde dragones tranquilos descansaban sobre nubes esponjosas después de un largo día llevando el viento.",
        "fr": "{childName} vivait près des écuries de nuages, où de doux dragons se reposaient sur des nuages moelleux après une longue journée à porter le vent.",
        "it": "{childName} viveva vicino alle stalle delle nuvole, dove draghi gentili riposavano su nuvole soffici dopo una lunga giornata a portare il vento.",
        "de": "{childName} lebte in der Nähe der Wolkenställe, wo sanfte Drachen nach einem langen Tag, an dem sie den Wind trugen, auf flauschigen Wolken ausruhten.",
    },
    {
        "family": "dragon_strawberry_garden",
        "en": "{childName} had a little garden where a tiny, friendly dragon liked to snooze among the strawberries.",
        "es": "{childName} tenía un pequeño jardín donde a un dragoncito simpático le gustaba echar la siesta entre las fresas.",
        "fr": "{childName} avait un petit jardin où un minuscule dragon tout gentil aimait faire la sieste parmi les fraises.",
        "it": "{childName} aveva un piccolo giardino dove a un draghetto simpatico piaceva sonnecchiare tra le fragole.",
        "de": "{childName} hatte einen kleinen Garten, in dem ein winziger, freundlicher Drache gern zwischen den Erdbeeren schlummerte.",
    },
    {
        "family": "dinosaur_museum_night",
        "en": "{childName} lived next to a quiet museum where, after the last visitor left, the dinosaur skeletons liked to stretch and yawn.",
        "es": "{childName} vivía al lado de un museo tranquilo donde, cuando se marchaba el último visitante, a los esqueletos de dinosaurio les gustaba estirarse y bostezar.",
        "fr": "{childName} habitait à côté d’un musée paisible où, une fois le dernier visiteur parti, les squelettes de dinosaures aimaient s’étirer et bâiller.",
        "it": "{childName} abitava accanto a un museo silenzioso dove, quando usciva l’ultimo visitatore, agli scheletri di dinosauro piaceva stiracchiarsi e sbadigliare.",
        "de": "{childName} wohnte neben einem stillen Museum, in dem sich die Dinosaurierskelette gern streckten und gähnten, sobald der letzte Besucher gegangen war.",
    },
    {
        "family": "dinosaur_island_farm",
        "en": "{childName} lived on a sunny island farm where friendly long-necked dinosaurs helped pick the highest apples.",
        "es": "{childName} vivía en una granja soleada de una isla, donde dinosaurios amables de cuello largo ayudaban a recoger las manzanas más altas.",
        "fr": "{childName} vivait dans une ferme ensoleillée sur une île, où de gentils dinosaures au long cou aidaient à cueillir les pommes les plus hautes.",
        "it": "{childName} viveva in una fattoria soleggiata su un’isola, dove gentili dinosauri dal collo lungo aiutavano a raccogliere le mele più alte.",
        "de": "{childName} lebte auf einem sonnigen Inselbauernhof, wo freundliche Langhalsdinosaurier halfen, die höchsten Äpfel zu pflücken.",
    },
    {
        "family": "dinosaur_puddle_park",
        "en": "{childName} played in a puddle park where a small, splashy dinosaur loved jumping in the biggest puddles.",
        "es": "{childName} jugaba en un parque de charcos donde a un pequeño dinosaurio salpicón le encantaba saltar en los charcos más grandes.",
        "fr": "{childName} jouait dans un parc à flaques où un petit dinosaure éclabousseur adorait sauter dans les plus grandes flaques.",
        "it": "{childName} giocava in un parco delle pozzanghere dove un piccolo dinosauro schizzone adorava saltare nelle pozzanghere più grandi.",
        "de": "{childName} spielte in einem Pfützenpark, in dem ein kleiner, spritziger Dinosaurier am liebsten in die größten Pfützen sprang.",
    },
    {
        "family": "fossil_dig",
        "en": "{childName} joined a fossil dig in the red hills, where every gentle brush of sand might uncover a dinosaur secret.",
        "es": "{childName} se unió a una excavación de fósiles en las colinas rojas, donde cada pasada suave del pincel sobre la arena podía descubrir un secreto de dinosaurio.",
        "fr": "{childName} rejoignit des fouilles de fossiles dans les collines rouges, où chaque doux coup de pinceau dans le sable pouvait révéler un secret de dinosaure.",
        "it": "{childName} si unì a uno scavo di fossili sulle colline rosse, dove ogni delicata pennellata nella sabbia poteva svelare un segreto di dinosauro.",
        "de": "{childName} machte bei einer Fossiliengrabung in den roten Hügeln mit, wo jeder sanfte Pinselstrich im Sand ein Dinosauriergeheimnis freilegen konnte.",
    },
    {
        "family": "princess_tea_garden",
        "en": "{childName} was invited to a palace tea garden where a kind young princess held picnics for the royal ducks.",
        "es": "{childName} recibió una invitación al jardín de té del palacio, donde una princesa joven y amable organizaba meriendas para los patos reales.",
        "fr": "{childName} reçut une invitation pour le jardin de thé du palais, où une jeune princesse bienveillante organisait des pique-niques pour les canards royaux.",
        "it": "{childName} ricevette un invito al giardino del tè del palazzo, dove una principessa giovane e gentile organizzava picnic per le anatre reali.",
        "de": "{childName} bekam eine Einladung in den Teegarten des Palastes, wo eine freundliche junge Prinzessin Picknicks für die königlichen Enten veranstaltete.",
    },
    {
        "family": "princess_lantern_festival",
        "en": "{childName} lived in a hilltop kingdom where a young princess lit the first lantern of the evening festival each night.",
        "es": "{childName} vivía en un reino en lo alto de una colina, donde cada noche una joven princesa encendía el primer farolillo de la fiesta de las linternas.",
        "fr": "{childName} vivait dans un royaume perché sur une colline, où chaque soir une jeune princesse allumait la première lanterne de la fête du soir.",
        "it": "{childName} viveva in un regno in cima a una collina, dove ogni sera una giovane principessa accendeva la prima lanterna della festa serale.",
        "de": "{childName} lebte in einem Königreich auf einem Hügel, wo jeden Abend eine junge Prinzessin die erste Laterne des Abendfestes anzündete.",
    },
    {
        "family": "princess_sky_ponies",
        "en": "{childName} lived below a castle in the clouds, where a brave princess looked after the kingdom's sky ponies.",
        "es": "{childName} vivía debajo de un castillo entre las nubes, donde una princesa valiente cuidaba de los ponis del cielo del reino.",
        "fr": "{childName} vivait sous un château dans les nuages, où une princesse courageuse prenait soin des poneys du ciel du royaume.",
        "it": "{childName} viveva sotto un castello tra le nuvole, dove una principessa coraggiosa si prendeva cura dei pony del cielo del regno.",
        "de": "{childName} lebte unter einem Schloss in den Wolken, wo eine mutige Prinzessin sich um die Himmelsponys des Königreichs kümmerte.",
    },
    {
        "family": "princess_palace_nursery",
        "en": "{childName} played in a little palace nursery where a friendly princess sang soft songs to the sleepy kittens.",
        "es": "{childName} jugaba en un pequeño cuarto de juegos del palacio, donde una princesa simpática cantaba canciones suaves a los gatitos dormilones.",
        "fr": "{childName} jouait dans une petite chambre d’enfants du palais, où une gentille princesse chantait des chansons douces aux chatons endormis.",
        "it": "{childName} giocava in una piccola stanza dei giochi del palazzo, dove una principessa simpatica cantava canzoni dolci ai gattini assonnati.",
        "de": "{childName} spielte in einem kleinen Palastkinderzimmer, wo eine freundliche Prinzessin den müden Kätzchen leise Lieder vorsang.",
    },
    {
        "family": "rock_pool_friends",
        "en": "{childName} loved the rock pools by the beach, where little crabs waved hello and starfish napped in the sun.",
        "es": "A {childName} le encantaban las pozas de roca junto a la playa, donde los cangrejitos saludaban y las estrellas de mar dormían la siesta al sol.",
        "fr": "{childName} adorait les flaques entre les rochers près de la plage, où de petits crabes disaient bonjour et où les étoiles de mer faisaient la sieste au soleil.",
        "it": "{childName} adorava le pozze tra gli scogli vicino alla spiaggia, dove i granchietti salutavano e le stelle marine sonnecchiavano al sole.",
        "de": "{childName} liebte die Felsenpfützen am Strand, wo kleine Krebse zum Gruß winkten und Seesterne in der Sonne schliefen.",
    },
    {
        "family": "bubble_reef_school",
        "en": "{childName} visited a bubble reef school where little fish practised blowing perfect round bubbles.",
        "es": "{childName} visitó una escuela del arrecife de burbujas, donde los pececitos practicaban cómo soplar burbujas perfectamente redondas.",
        "fr": "{childName} visita une école du récif aux bulles, où de petits poissons s’exerçaient à souffler des bulles parfaitement rondes.",
        "it": "{childName} visitò una scuola della barriera delle bolle, dove i pesciolini si esercitavano a soffiare bolle perfettamente rotonde.",
        "de": "{childName} besuchte eine Blubberriff-Schule, in der kleine Fische übten, perfekt runde Blasen zu pusten.",
    },
]

# 10 Nov 2026: 22 more openings (most do not start with the child's name). Used only with BEDTIME_PROMPTS_V5 on.
OPENING_SEED_FAMILIES_V5 = [
    {
        "family": "dragon_laundry",
        "en": "On washing day, the warm steam over {childName}'s street came from a dragon who dried the whole town's socks with one long, sleepy sigh.",
        "es": "Los días de colada, el vapor tibio sobre la calle de {childName} salía de un dragón que secaba los calcetines de todo el pueblo con un largo suspiro dormilón.",
        "fr": "Les jours de lessive, la vapeur tiède au-dessus de la rue de {childName} venait d’un dragon qui séchait les chaussettes de toute la ville d’un long soupir endormi.",
        "it": "Nei giorni di bucato, il vapore tiepido sopra la strada di {childName} veniva da un drago che asciugava i calzini di tutto il paese con un lungo sospiro assonnato.",
        "de": "An Waschtagen kam der warme Dampf über {childName}s Straße von einem Drachen, der mit einem langen, schläfrigen Seufzer die Socken der ganzen Stadt trocknete.",
        "v5": True,
    },
    {
        "family": "dragon_lost_property",
        "en": "Every evening, the dragons of Crumble Hill brought their lost things to the little lost-property window, where {childName} helped stamp the labels.",
        "es": "Cada tarde, los dragones de la Colina Migaja llevaban sus cosas perdidas a la ventanilla de objetos perdidos, donde {childName} ayudaba a sellar las etiquetas.",
        "fr": "Chaque soir, les dragons de la colline Miette apportaient leurs objets perdus au petit guichet des objets trouvés, où {childName} aidait à tamponner les étiquettes.",
        "it": "Ogni sera, i draghi della Collina Briciola portavano le loro cose perse allo sportellino degli oggetti smarriti, dove {childName} aiutava a timbrare le etichette.",
        "de": "Jeden Abend brachten die Drachen vom Krümelhügel ihre verlorenen Sachen zum kleinen Fundbüro-Fenster, wo {childName} beim Stempeln der Etiketten half.",
        "v5": True,
    },
    {
        "family": "princess_royal_kitchen",
        "en": "The royal kitchen always smelled of warm jam on the night the princess and {childName} baked the midnight pie together.",
        "es": "La cocina real siempre olía a mermelada tibia la noche en que la princesa y {childName} horneaban juntas la tarta de medianoche.",
        "fr": "La cuisine royale sentait toujours la confiture tiède le soir où la princesse et {childName} préparaient ensemble la tarte de minuit.",
        "it": "La cucina reale profumava sempre di marmellata calda la sera in cui la principessa e {childName} preparavano insieme la torta di mezzanotte.",
        "de": "Die königliche Küche duftete immer nach warmer Marmelade an dem Abend, an dem die Prinzessin und {childName} zusammen den Mitternachtskuchen backten.",
        "v5": True,
    },
    {
        "family": "princess_moving_maze",
        "en": "Behind the palace grew a hedge maze that moved one path every night, and the princess always asked {childName} to help find the way to the fountain.",
        "es": "Detrás del palacio crecía un laberinto de setos que cambiaba un camino cada noche, y la princesa siempre pedía a {childName} que la ayudara a encontrar la fuente.",
        "fr": "Derrière le palais poussait un labyrinthe de haies qui déplaçait un chemin chaque nuit, et la princesse demandait toujours à {childName} de l’aider à retrouver la fontaine.",
        "it": "Dietro il palazzo cresceva un labirinto di siepi che spostava un sentiero ogni notte, e la principessa chiedeva sempre a {childName} di aiutarla a trovare la fontana.",
        "de": "Hinter dem Palast wuchs ein Heckenlabyrinth, das jede Nacht einen Weg verschob, und die Prinzessin bat {childName} immer, den Weg zum Brunnen zu finden.",
        "v5": True,
    },
    {
        "family": "space_lunchbox_rocket",
        "en": "Every Friday, {childName} packed the lunchboxes for the astronauts on the moon and waited in the back garden for the little silver rocket that came to collect them.",
        "es": "Cada viernes, {childName} preparaba las fiambreras de los astronautas de la luna y esperaba en el jardín al pequeño cohete plateado que venía a recogerlas.",
        "fr": "Chaque vendredi, {childName} préparait les boîtes à goûter des astronautes de la lune et attendait dans le jardin la petite fusée argentée qui venait les chercher.",
        "it": "Ogni venerdì, {childName} preparava i cestini del pranzo per gli astronauti sulla luna e aspettava in giardino il piccolo razzo d’argento che veniva a prenderli.",
        "de": "Jeden Freitag packte {childName} die Brotdosen für die Astronauten auf dem Mond und wartete im Garten auf die kleine silberne Rakete, die sie abholte.",
        "v5": True,
    },
    {
        "family": "space_comet_lake",
        "en": "On the hill behind {childName}'s house, comets came down at night to drink from the lake, their tails fizzing softly in the water.",
        "es": "En la colina detrás de la casa de {childName}, los cometas bajaban de noche a beber del lago, y sus colas chisporroteaban suavemente en el agua.",
        "fr": "Sur la colline derrière la maison de {childName}, les comètes descendaient la nuit boire au lac, leur queue pétillant doucement dans l’eau.",
        "it": "Sulla collina dietro la casa di {childName}, di notte le comete scendevano a bere al lago, e le loro code frizzavano piano nell’acqua.",
        "de": "Auf dem Hügel hinter {childName}s Haus kamen nachts Kometen herunter, um aus dem See zu trinken, und ihre Schweife sprudelten leise im Wasser.",
        "v5": True,
    },
    {
        "family": "animal_night_vet",
        "en": "When the moon came up, {childName} helped at the night vet, where owls, hedgehogs and badgers queued politely for their check-ups.",
        "es": "Cuando salía la luna, {childName} ayudaba en el veterinario nocturno, donde búhos, erizos y tejones hacían cola con educación para su revisión.",
        "fr": "Quand la lune se levait, {childName} aidait chez le vétérinaire de nuit, où hiboux, hérissons et blaireaux faisaient poliment la queue pour leur visite.",
        "it": "Quando sorgeva la luna, {childName} aiutava dal veterinario notturno, dove gufi, ricci e tassi facevano educatamente la fila per la visita.",
        "de": "Wenn der Mond aufging, half {childName} beim Nachttierarzt, wo Eulen, Igel und Dachse höflich für ihre Untersuchung anstanden.",
        "v5": True,
    },
    {
        "family": "animal_country_bus",
        "en": "The little country bus stopped outside {childName}'s gate, and today its only passengers were a goose with a suitcase and three very sleepy lambs.",
        "es": "El pequeño autobús del campo paró ante la verja de {childName}, y hoy sus únicos pasajeros eran una oca con maleta y tres corderitos muy dormilones.",
        "fr": "Le petit car de campagne s’arrêta devant le portail de {childName}, et aujourd’hui ses seuls passagers étaient une oie avec une valise et trois agneaux très endormis.",
        "it": "Il piccolo autobus di campagna si fermò davanti al cancello di {childName}, e oggi i suoi unici passeggeri erano un’oca con la valigia e tre agnellini molto assonnati.",
        "de": "Der kleine Landbus hielt vor {childName}s Gartentor, und heute waren seine einzigen Fahrgäste eine Gans mit Koffer und drei sehr verschlafene Lämmer.",
        "v5": True,
    },
    {
        "family": "adventure_wet_ink_maps",
        "en": "Down a crooked street, {childName} found a map shop where the maps were still being drawn, and the ink was still wet at the edges of the world.",
        "es": "Al final de una calle torcida, {childName} encontró una tienda de mapas que aún se estaban dibujando, con la tinta todavía húmeda en los bordes del mundo.",
        "fr": "Au bout d’une rue tordue, {childName} trouva une boutique de cartes encore en train d’être dessinées, l’encre toute fraîche au bord du monde.",
        "it": "In fondo a una strada storta, {childName} trovò un negozio di mappe ancora in disegno, con l’inchiostro bagnato ai bordi del mondo.",
        "de": "In einer krummen Gasse fand {childName} einen Kartenladen, in dem die Karten noch gezeichnet wurden und die Tinte am Rand der Welt noch feucht war.",
        "v5": True,
    },
    {
        "family": "adventure_kite_hill",
        "en": "On the windiest hill in town, {childName} flew a kite so high that something up in the clouds tugged back.",
        "es": "En la colina más ventosa del pueblo, {childName} hizo volar una cometa tan alto que algo, allá en las nubes, tiró de vuelta.",
        "fr": "Sur la colline la plus venteuse de la ville, {childName} fit voler un cerf-volant si haut que quelque chose, là-haut dans les nuages, tira en retour.",
        "it": "Sulla collina più ventosa del paese, {childName} fece volare un aquilone così in alto che qualcosa, su tra le nuvole, tirò di rimando.",
        "de": "Auf dem windigsten Hügel der Stadt ließ {childName} einen Drachen so hoch steigen, dass etwas oben in den Wolken zurückzog.",
        "v5": True,
    },
    {
        "family": "underwater_bottle_post",
        "en": "Every morning, a bottle bobbed into the bay where {childName} lived, and every bottle held a letter written in seaweed ink.",
        "es": "Cada mañana, una botella llegaba flotando a la bahía donde vivía {childName}, y cada botella traía una carta escrita con tinta de algas.",
        "fr": "Chaque matin, une bouteille flottait jusqu’à la baie où vivait {childName}, et chaque bouteille contenait une lettre écrite à l’encre d’algue.",
        "it": "Ogni mattina, una bottiglia arrivava galleggiando nella baia dove viveva {childName}, e ogni bottiglia conteneva una lettera scritta con inchiostro d’alghe.",
        "de": "Jeden Morgen schaukelte eine Flasche in die Bucht, in der {childName} wohnte, und jede Flasche enthielt einen Brief in Seetang-Tinte.",
        "v5": True,
    },
    {
        "family": "underwater_submarine_bakery",
        "en": "A round yellow submarine sat in the harbour, but it was really a bakery, and {childName} helped hand warm seaweed buns to the fish at its windows.",
        "es": "En el puerto había un submarino amarillo y redondo que en realidad era una panadería, y {childName} ayudaba a dar bollos de algas calentitos a los peces de sus ventanas.",
        "fr": "Un sous-marin jaune et rond était amarré au port, mais c’était en vérité une boulangerie, et {childName} aidait à tendre des brioches aux algues aux poissons des hublots.",
        "it": "Nel porto c’era un sottomarino giallo e rotondo che in realtà era una panetteria, e {childName} aiutava a porgere panini caldi alle alghe ai pesci dei finestrini.",
        "de": "Im Hafen lag ein rundes gelbes U-Boot, das eigentlich eine Bäckerei war, und {childName} reichte den Fischen an den Bullaugen warme Seetangbrötchen.",
        "v5": True,
    },
    {
        "family": "dinosaur_school_bus",
        "en": "The school bus in {childName}'s town was pulled by a gentle long-necked dinosaur who stopped for every puddle and every duck.",
        "es": "El autobús escolar del pueblo de {childName} lo tiraba un dinosaurio de cuello largo y tranquilo que se paraba ante cada charco y cada pato.",
        "fr": "Le car scolaire de la ville de {childName} était tiré par un doux dinosaure au long cou qui s’arrêtait devant chaque flaque et chaque canard.",
        "it": "Lo scuolabus del paese di {childName} era trainato da un dinosauro gentile dal collo lungo che si fermava per ogni pozzanghera e ogni anatra.",
        "de": "Der Schulbus in {childName}s Stadt wurde von einem sanften Langhals-Dinosaurier gezogen, der bei jeder Pfütze und jeder Ente anhielt.",
        "v5": True,
    },
    {
        "family": "dinosaur_egg_nursery",
        "en": "At the dinosaur egg nursery, every egg had a name tag and a knitted blanket, and tonight {childName} was on the night shift.",
        "es": "En la guardería de huevos de dinosaurio, cada huevo tenía su etiqueta con nombre y una mantita de punto, y esta noche a {childName} le tocaba el turno de noche.",
        "fr": "À la nurserie des œufs de dinosaures, chaque œuf avait une étiquette et une couverture tricotée, et ce soir, {childName} était de garde de nuit.",
        "it": "Al nido delle uova di dinosauro, ogni uovo aveva un cartellino col nome e una copertina di lana, e stanotte toccava a {childName} il turno di notte.",
        "de": "In der Dinosaurier-Eierstube hatte jedes Ei ein Namensschild und eine gestrickte Decke, und heute Nacht hatte {childName} Nachtdienst.",
        "v5": True,
    },
    {
        "family": "magic_weather_umbrellas",
        "en": "Above the umbrella shop where {childName} lived, every umbrella made its own weather, and the snowy one sneezed whenever the door opened.",
        "es": "En la tienda de paraguas donde vivía {childName}, cada paraguas hacía su propio tiempo, y el de nieve estornudaba cada vez que se abría la puerta.",
        "fr": "Dans la boutique de parapluies où vivait {childName}, chaque parapluie faisait sa propre météo, et celui de la neige éternuait chaque fois que la porte s’ouvrait.",
        "it": "Nel negozio di ombrelli dove viveva {childName}, ogni ombrello faceva il suo tempo, e quello della neve starnutiva ogni volta che si apriva la porta.",
        "de": "Im Schirmladen, in dem {childName} wohnte, machte jeder Schirm sein eigenes Wetter, und der Schneeschirm nieste jedes Mal, wenn die Tür aufging.",
        "v5": True,
    },
    {
        "family": "magic_wizard_cafe",
        "en": "At the corner café where {childName} had breakfast, the hot chocolate was stirred by a wizard with a wooden spoon for a wand, and he never, ever got the colour right.",
        "es": "En el café de la esquina donde desayunaba {childName}, el chocolate caliente lo removía un mago que usaba una cuchara de madera como varita, y nunca, nunca acertaba con el color.",
        "fr": "Au café du coin où {childName} prenait son petit-déjeuner, le chocolat chaud était remué par un magicien dont la baguette était une cuillère en bois, et il ne trouvait jamais, jamais la bonne couleur.",
        "it": "Al caffè all’angolo dove {childName} faceva colazione, la cioccolata calda la mescolava un mago che usava un cucchiaio di legno come bacchetta, e non indovinava mai, mai il colore giusto.",
        "de": "Im Eckcafé, in dem {childName} frühstückte, rührte ein Zauberer mit einem Holzlöffel als Zauberstab den Kakao um, und er traf nie, wirklich nie die richtige Farbe.",
        "v5": True,
    },
    {
        "family": "forest_acorn_library",
        "en": "High in an old oak, the squirrels ran a lending library of acorn-sized books, and {childName} was the only human with a library card.",
        "es": "En lo alto de un viejo roble, las ardillas tenían una biblioteca de libros del tamaño de una bellota, y {childName} era la única persona con carné.",
        "fr": "Tout en haut d’un vieux chêne, les écureuils tenaient une bibliothèque de livres grands comme des glands, et {childName} était le seul humain à avoir une carte.",
        "it": "In cima a una vecchia quercia, gli scoiattoli gestivano una biblioteca di libri grandi come ghiande, e {childName} era l’unico umano con la tessera.",
        "de": "Hoch oben in einer alten Eiche führten die Eichhörnchen eine Bücherei mit eichelgroßen Büchern, und {childName} war der einzige Mensch mit Leseausweis.",
        "v5": True,
    },
    {
        "family": "forest_firefly_bridge",
        "en": "Every night, {childName} crossed the little rope bridge over the stream, and the fireflies along its rails lit up one by one to say hello.",
        "es": "Cada noche, {childName} cruzaba el puentecito de cuerda sobre el arroyo, y las luciérnagas de las barandillas se encendían una a una para saludar.",
        "fr": "Chaque soir, {childName} traversait le petit pont de corde au-dessus du ruisseau, et les lucioles le long des rampes s’allumaient une à une pour dire bonjour.",
        "it": "Ogni sera, {childName} attraversava il ponticello di corda sul ruscello, e le lucciole lungo le ringhiere si accendevano una a una per salutare.",
        "de": "Jeden Abend ging {childName} über die kleine Seilbrücke am Bach, und die Glühwürmchen am Geländer leuchteten eins nach dem anderen zur Begrüßung auf.",
        "v5": True,
    },
    {
        "family": "winter_sock_sledge",
        "en": "When the first snow came, {childName} delivered warm socks by sledge to every animal burrow on the hill.",
        "es": "Cuando caía la primera nieve, {childName} repartía calcetines calentitos en trineo por todas las madrigueras de la colina.",
        "fr": "Quand tombait la première neige, {childName} livrait en luge des chaussettes chaudes à tous les terriers de la colline.",
        "it": "Quando arrivava la prima neve, {childName} consegnava calzini caldi con la slitta a ogni tana della collina.",
        "de": "Wenn der erste Schnee fiel, brachte {childName} mit dem Schlitten warme Socken zu jedem Tierbau am Hügel.",
        "v5": True,
    },
    {
        "family": "winter_owl_skating",
        "en": "On the frozen pond behind {childName}'s house, an old owl ran a skating school for anyone brave enough to wobble.",
        "es": "En el estanque helado detrás de la casa de {childName}, un viejo búho dirigía una escuela de patinaje para quien se atreviera a tambalearse.",
        "fr": "Sur l’étang gelé derrière la maison de {childName}, un vieux hibou tenait une école de patinage pour tous ceux qui osaient vaciller.",
        "it": "Sullo stagno ghiacciato dietro la casa di {childName}, un vecchio gufo dirigeva una scuola di pattinaggio per chiunque avesse il coraggio di traballare.",
        "de": "Auf dem zugefrorenen Teich hinter {childName}s Haus leitete eine alte Eule eine Eislaufschule für alle, die sich zu wackeln trauten.",
        "v5": True,
    },
    {
        "family": "hero_cape_repair",
        "en": "Behind the bakery was a tiny shop that mended superhero capes, and on Saturdays {childName} helped sew on the shiny letters.",
        "es": "Detrás de la panadería había una tiendecita que arreglaba capas de superhéroes, y los sábados {childName} ayudaba a coser las letras brillantes.",
        "fr": "Derrière la boulangerie se cachait une minuscule boutique qui réparait les capes de super-héros, et le samedi, {childName} aidait à coudre les lettres brillantes.",
        "it": "Dietro la panetteria c’era una botteguccia che riparava i mantelli dei supereroi, e il sabato {childName} aiutava a cucire le lettere luccicanti.",
        "de": "Hinter der Bäckerei lag ein winziger Laden, der Superheldenumhänge flickte, und samstags half {childName}, die glänzenden Buchstaben anzunähen.",
        "v5": True,
    },
    {
        "family": "hero_rooftop_garden",
        "en": "Up on the town's tallest roof grew a secret garden, where retired superheroes watered their tomatoes and {childName} was allowed to visit after school.",
        "es": "En el tejado más alto del pueblo crecía un jardín secreto, donde los superhéroes jubilados regaban sus tomates y {childName} podía ir de visita después del cole.",
        "fr": "Sur le plus haut toit de la ville poussait un jardin secret, où les super-héros à la retraite arrosaient leurs tomates, et {childName} avait le droit d’y venir après l’école.",
        "it": "Sul tetto più alto del paese cresceva un giardino segreto, dove i supereroi in pensione annaffiavano i pomodori e {childName} poteva andare dopo la scuola.",
        "de": "Auf dem höchsten Dach der Stadt wuchs ein geheimer Garten, in dem pensionierte Superhelden ihre Tomaten gossen, und {childName} durfte nach der Schule vorbeikommen.",
        "v5": True,
    },
]
OPENING_SEED_FAMILIES.extend(OPENING_SEED_FAMILIES_V5)

# Backward-compatible English seed list kept for any older imports/tests.
OPENING_SEEDS = [seed["en"] for seed in OPENING_SEED_FAMILIES]


# Phase 10C: age-appropriate seed families.
# These rules keep the opening worlds matched to the child's comprehension level.
# Younger ages get familiar, low-load places; older ages may get broader fantasy worlds.
AGE_SEED_FAMILY_ALLOWLIST = {
    "0_2": {
        "pillow_harbour",
        "hidden_garden_gate",
        "meadow_clock",
        "moon_bakery",
        "dinosaur_kindergarten",
        "dragon_nursery",
        "dragon_strawberry_garden",
        "dinosaur_puddle_park",
        "princess_palace_nursery",
        "rock_pool_friends",
    },
    "3_4": {
        "pillow_harbour",
        "hidden_garden_gate",
        "moon_bakery",
        "forest_school",
        "toymaker_workshop",
        "dinosaur_kindergarten",
        "rainbow_garden",
        "sleepy_forest_path",
        "lantern_treehouse",
        "dragon_nursery",
        "dragon_bakery",
        "dragon_strawberry_garden",
        "dinosaur_puddle_park",
        "princess_tea_garden",
        "princess_palace_nursery",
        "rock_pool_friends",
        "bubble_reef_school",
    },
    "5_6": {
        "sleepy_forest_path",
        "lantern_treehouse",
        "hidden_garden_gate",
        "moonlit_library",
        "seaside_cave",
        "sleepy_castle_hall",
        "glowing_attic",
        "river_of_stars",
        "pillow_harbour",
        "dragon_market",
        "glass_slipper_cafe",
        "dragon_post_office",
        "moon_bakery",
        "forest_school",
        "toymaker_workshop",
        "star_painter_cottage",
        "cloud_circus",
        "rainbow_garden",
        "sleepy_puppet_theatre",
        "honeybee_palace",
        "little_lighthouse_cafe",
        "dinosaur_kindergarten",
        "dragon_nursery",
        "dragon_lighthouse",
        "dragon_bakery",
        "dragon_flying_school",
        "dinosaur_island_farm",
        "dinosaur_puddle_park",
        "princess_tea_garden",
        "princess_lantern_festival",
        "rock_pool_friends",
        "bubble_reef_school",
    },
    "7_8": {
        "sleepy_forest_path",
        "lantern_treehouse",
        "hidden_garden_gate",
        "cloud_island",
        "moonlit_library",
        "seaside_cave",
        "sleepy_castle_hall",
        "glowing_attic",
        "snowy_village",
        "river_of_stars",
        "meadow_clock",
        "pillow_harbour",
        "underwater_palace",
        "pirate_harbour",
        "dragon_market",
        "northern_lights_village",
        "sky_train_station",
        "whale_island",
        "enchanted_hot_air_balloon",
        "glass_slipper_cafe",
        "dragon_post_office",
        "moon_bakery",
        "forest_school",
        "toymaker_workshop",
        "star_painter_cottage",
        "cloud_circus",
        "mermaid_library",
        "rainbow_garden",
        "clockwork_greenhouse",
        "sleepy_puppet_theatre",
        "honeybee_palace",
        "dream_train_carriage",
        "little_lighthouse_cafe",
        "dinosaur_kindergarten",
        "dragon_nursery",
        "dragon_lighthouse",
        "dragon_bakery",
        "dragon_flying_school",
        "dragon_cloud_stables",
        "dinosaur_museum_night",
        "dinosaur_island_farm",
        "fossil_dig",
        "princess_tea_garden",
        "princess_lantern_festival",
        "princess_sky_ponies",
        "bubble_reef_school",
    },
    "9_10": {
        "sleepy_forest_path",
        "lantern_treehouse",
        "hidden_garden_gate",
        "cloud_island",
        "moonlit_library",
        "seaside_cave",
        "sleepy_castle_hall",
        "glowing_attic",
        "snowy_village",
        "river_of_stars",
        "meadow_clock",
        "amazon_treehouse",
        "nile_river_boat",
        "desert_caravan",
        "underwater_palace",
        "pirate_harbour",
        "dragon_market",
        "crystal_cavern",
        "northern_lights_village",
        "sky_train_station",
        "jungle_waterfall",
        "hidden_dinosaur_valley",
        "whale_island",
        "floating_cloud_city",
        "enchanted_hot_air_balloon",
        "glass_slipper_cafe",
        "dragon_post_office",
        "moon_bakery",
        "forest_school",
        "toymaker_workshop",
        "star_painter_cottage",
        "cloud_circus",
        "mermaid_library",
        "rainbow_garden",
        "clockwork_greenhouse",
        "sleepy_puppet_theatre",
        "honeybee_palace",
        "dream_train_carriage",
        "little_lighthouse_cafe",
        "dragon_nursery",
        "dragon_lighthouse",
        "dragon_bakery",
        "dragon_flying_school",
        "dragon_cloud_stables",
        "dinosaur_museum_night",
        "dinosaur_island_farm",
        "fossil_dig",
        "princess_lantern_festival",
        "princess_sky_ponies",
    },
    "11_12": set(),
}

# 10 Nov 2026: new v5 openings by age band.
AGE_SEED_FAMILY_ALLOWLIST['3_4'].update(['animal_country_bus', 'dinosaur_school_bus', 'dragon_laundry', 'forest_firefly_bridge', 'princess_royal_kitchen', 'underwater_submarine_bakery', 'winter_sock_sledge'])
AGE_SEED_FAMILY_ALLOWLIST['5_6'].update(['adventure_kite_hill', 'adventure_wet_ink_maps', 'animal_country_bus', 'animal_night_vet', 'dinosaur_egg_nursery', 'dinosaur_school_bus', 'dragon_laundry', 'dragon_lost_property', 'forest_acorn_library', 'forest_firefly_bridge', 'hero_cape_repair', 'hero_rooftop_garden', 'magic_weather_umbrellas', 'magic_wizard_cafe', 'princess_moving_maze', 'princess_royal_kitchen', 'space_comet_lake', 'space_lunchbox_rocket', 'underwater_bottle_post', 'underwater_submarine_bakery', 'winter_owl_skating', 'winter_sock_sledge'])
AGE_SEED_FAMILY_ALLOWLIST['7_8'].update(['adventure_kite_hill', 'adventure_wet_ink_maps', 'animal_country_bus', 'animal_night_vet', 'dinosaur_egg_nursery', 'dinosaur_school_bus', 'dragon_laundry', 'dragon_lost_property', 'forest_acorn_library', 'forest_firefly_bridge', 'hero_cape_repair', 'hero_rooftop_garden', 'magic_weather_umbrellas', 'magic_wizard_cafe', 'princess_moving_maze', 'princess_royal_kitchen', 'space_comet_lake', 'space_lunchbox_rocket', 'underwater_bottle_post', 'underwater_submarine_bakery', 'winter_owl_skating', 'winter_sock_sledge'])
AGE_SEED_FAMILY_ALLOWLIST['9_10'].update(['adventure_kite_hill', 'adventure_wet_ink_maps', 'animal_country_bus', 'animal_night_vet', 'dinosaur_egg_nursery', 'dinosaur_school_bus', 'dragon_laundry', 'dragon_lost_property', 'forest_acorn_library', 'forest_firefly_bridge', 'hero_cape_repair', 'hero_rooftop_garden', 'magic_weather_umbrellas', 'magic_wizard_cafe', 'princess_moving_maze', 'princess_royal_kitchen', 'space_comet_lake', 'space_lunchbox_rocket', 'underwater_bottle_post', 'underwater_submarine_bakery', 'winter_owl_skating', 'winter_sock_sledge'])

AGE_HUMOUR_PROFILES = {
    "0_2": {
        "quirks": [
            "likes saying hello to animals",
            "claps when something wobbles",
            "keeps a soft toy close",
            "giggles at funny sounds",
        ],
        "events": [
            "a duck says the wrong sound and everyone smiles",
            "a cushion gives a tiny squeak and points the way",
            "a sleepy animal wears a blanket like a hat",
        ],
        "instruction": "Use one very simple smile moment: a funny sound, a wobbly hat, or an animal doing one silly thing.",
    },
    "3_4": {
        "quirks": [
            "loves funny animal sounds",
            "counts snacks out loud",
            "waves at every animal",
            "keeps a favourite pebble in a pocket",
        ],
        "events": [
            "a small animal puts a hat on backwards and walks the wrong way",
            "a dragon sneezes one bubble that lands on someone's nose",
            "a rabbit takes an instruction too literally and carries a spoon like a flag",
        ],
        "instruction": "Use 1-2 clear visual giggles that a preschool child can picture immediately.",
    },
    "5_6": {
        "quirks": [
            "packs one unnecessary snack for emergencies",
            "names every tiny creature they meet",
            "talks to important objects before using them",
            "counts steps when thinking",
        ],
        "events": [
            "a helper misunderstands the plan and proudly brings the wrong object first",
            "a dragon sneezes a harmless puff that reveals the next clue",
            "a squirrel's oversized hat slips down and accidentally shows where to look",
            "a map folds itself into a paper bird and lands on the useful clue",
        ],
        "instruction": "Use two warm giggle moments: one visual mishap and one simple misunderstanding. At least one must help the plot.",
    },
    "7_8": {
        "quirks": [
            "keeps tiny notes in unexpected pockets",
            "cannot resist making things neat before solving them",
            "collects unusual buttons",
            "gives serious names to silly objects",
        ],
        "events": [
            "a side character follows the instruction exactly but in the least helpful way",
            "a clue is discovered because someone trips over their own overpacked bag",
            "a grumpy helper says a dramatic phrase at completely the wrong time",
            "a magical object behaves like a stubborn pet before revealing its purpose",
        ],
        "instruction": "Use character-based humour that still feels gentle; the joke should reveal personality or create a useful clue.",
    },
    "9_10": {
        "quirks": [
            "keeps a notebook of odd rules",
            "notices patterns other people miss",
            "uses overly careful plans that need changing",
            "gives practical advice to very impractical creatures",
        ],
        "events": [
            "a formal rule is misunderstood in a funny but useful way",
            "a character's over-complicated plan fails, then inspires a simpler solution",
            "a serious helper is embarrassed by a harmless but revealing mistake",
            "a strange tradition creates a comic obstacle that the child must interpret",
        ],
        "instruction": "Use smarter situational humour, but keep it warm, not sarcastic. The humour should expose the real problem.",
    },
    "11_12": {
        "quirks": [
            "notices contradictions in rules",
            "uses dry but kind observations",
            "keeps calm when adults overcomplicate things",
            "tests ideas before trusting them",
        ],
        "events": [
            "a grand tradition turns out to be based on a small misunderstanding",
            "an impressive title hides a very ordinary problem",
            "a complicated system fails because everyone ignored a simple detail",
            "a formal ceremony goes slightly wrong in a way that reveals the solution",
        ],
        "instruction": "Use age-older wit through irony, over-formality, or clever misunderstanding, but avoid sarcasm or meanness.",
    },
}

# Phase 7: weighted away from object-retrieval as the default.
# Object stories still exist, but emotional / relationship / mystery shapes should win more often.
STORY_ARCHETYPE_WEIGHTS = [
    ("mystery_to_solve", 15),
    ("rescue_mission", 13),
    ("secret_hidden_place", 11),
    ("helping_rivals_become_friends", 11),
    ("preparing_for_celebration", 10),
    ("mistaken_identity", 9),
    ("two_paths_choice", 9),
    ("delivery_mission", 8),
    ("race_against_time", 7),
    ("magical_competition", 6),
    ("lost_object", 4),
    ("broken_spell_or_magic", 4),
    ("treasure_hunt", 3),
    ("repair_something_magical", 3),
]

EMOTIONAL_STORY_TYPES = [
    "friendship",
    "courage",
    "kindness",
    "celebration",
    "mystery",
    "helping someone",
    "family adventure",
    "making a mistake and putting it right",
    "learning patience",
    "discovering a hidden talent",
    "funny misunderstanding",
    "teamwork",
    "welcoming someone new",
    "sharing something precious",
    "keeping a promise",
    "asking for help",
]

CHARACTER_TRAITS = [
    "shy",
    "brave",
    "clumsy",
    "curious",
    "impatient",
    "funny",
    "forgetful",
    "gentle",
    "confident",
    "creative",
    "cheerful",
    "nervous",
    "determined",
    "dreamy",
]

FUNNY_QUIRKS = [
    "loves sandwiches",
    "collects shiny buttons",
    "always wears boots",
    "sings while working",
    "is scared of butterflies",
    "carries too many snacks",
    "forgets names",
    "speaks in rhymes",
    "cannot stop collecting pebbles",
    "thinks every cloud looks like a sandwich",
    "always packs far too many snacks",
    "names every ladybird they meet",
    "believes hats have feelings",
    "keeps talking to their shoes",
    "cannot resist counting things",
    "waves at every fish",
    "tries to teach birds to sing",
    "puts important things in strange places",
]

PLOT_HUMOUR_EVENTS = [
    "a dragon sneezes and accidentally reveals a secret door",
    "a rabbit loses its spoon and discovers an important clue",
    "a squirrel wears the wrong hat and causes a funny misunderstanding",
    "a teacup rolls away and leads everyone to a hidden place",
    "a map gets folded into a paper bird and flies off",
    "a shy owl gives the wrong directions at first",
    "a bear mistakes a recipe for a treasure map",
    "a tiny boat floats away carrying an important message",
    "a bell tree rings because someone sat on a branch",
    "a sleepy badger fixes the wrong thing before finding the real problem",
]

STORY_ARCHETYPE_INSTRUCTIONS = {
    "mystery_to_solve": {
        "label": "Mystery to Solve",
        "rules": [
            "Begin with a question, clue, strange change, missing sign, unusual sound, or confusing event.",
            "Include 2-3 gentle clues before the answer becomes clear.",
            "The child should notice details and connect clues rather than simply being told the answer.",
            "The resolution should reveal why the mystery happened and include a warm, reassuring outcome.",
        ],
    },
    "rescue_mission": {
        "label": "Rescue Mission",
        "rules": [
            "Someone or something needs safe, gentle help, but there must be no frightening danger.",
            "The first rescue idea should not fully work or should reveal a second step.",
            "The child should use kindness, patience, creativity, or teamwork to solve the problem.",
            "End with relief, gratitude shown through action, and a concrete callback image.",
        ],
    },
    "lost_object": {
        "label": "Lost Object",
        "rules": [
            "An important object is missing and the world cannot work properly without it.",
            "Follow clues, wrong turns, or mistaken assumptions before finding the truth.",
            "The object should matter emotionally or practically, not just be treasure.",
            "The object should return in the final image or ending callback.",
        ],
    },
    "secret_hidden_place": {
        "label": "Secret Hidden Place",
        "rules": [
            "The story leads to a place that is hidden, forgotten, or only opens in a special way.",
            "The hidden place must have its own simple rule, tradition, or problem.",
            "The child should earn entry through a choice, kindness, observation, or courage.",
            "The ending should suggest the place still exists after bedtime.",
        ],
    },
    "broken_spell_or_magic": {
        "label": "Broken Spell or Broken Magic",
        "rules": [
            "Something magical is not working correctly: a spell, bridge, map, fountain, lantern, song, or sky-sign.",
            "The first fix should not fully work and should reveal what is really wrong.",
            "The solution should require the moral in action rather than a magic word alone.",
            "Show the magic working again through a specific visual change.",
        ],
    },
    "delivery_mission": {
        "label": "Delivery Mission",
        "rules": [
            "The child must deliver something meaningful before it is needed.",
            "The journey should include one obstacle, delay, or choice about helping someone else on the way.",
            "The delivered item should solve a concrete bedtime-safe problem.",
            "End with the delivered item creating a final comforting image.",
        ],
    },
    "treasure_hunt": {
        "label": "Treasure Hunt",
        "rules": [
            "The treasure should be surprising, meaningful, or useful, not just gold or jewels.",
            "Use clues, maps, riddles, marks, or signs that the child can follow.",
            "Include one misleading clue or obstacle before the real treasure is found.",
            "The treasure should connect to the moral and final callback.",
        ],
    },
    "two_paths_choice": {
        "label": "Two Paths / Difficult Choice",
        "rules": [
            "At some point the child must choose between two reasonable options.",
            "Neither choice should be obviously perfect; each should have a small cost or consequence.",
            "The story should show why the chosen path matters through events, not explanation.",
            "The ending should gently honour the choice the child made.",
        ],
    },
    "repair_something_magical": {
        "label": "Repair Something Magical",
        "rules": [
            "A magical object, place, machine, instrument, garden, bridge, or vehicle needs repairing.",
            "The child should gather or discover the missing piece through action.",
            "A first repair attempt should partly work, then reveal what still needs attention.",
            "The completed repair should create a memorable final image.",
        ],
    },
    "helping_rivals_become_friends": {
        "label": "Helping Rivals Become Friends",
        "rules": [
            "Two characters want different things or misunderstand one another.",
            "The child should listen, notice what each side needs, and help them cooperate.",
            "Avoid lectures; show the friendship through shared action.",
            "End with the two characters doing something together that they could not do alone.",
        ],
    },
    "race_against_time": {
        "label": "Race Against Time",
        "rules": [
            "There is a soft bedtime-safe countdown: before moonrise, before the last lantern dims, before the tide turns, or before the celebration begins.",
            "Keep urgency gentle, not frightening.",
            "Include one delay that forces the child to choose what matters most.",
            "The resolution should arrive just in time and then slow into a calm ending.",
        ],
    },
    "magical_competition": {
        "label": "Magical Competition",
        "rules": [
            "The story includes a friendly contest, performance, game, or challenge with clear rounds or tasks.",
            "Winning should not be the main lesson; kindness, creativity, honesty, or teamwork should matter more.",
            "Include one setback during the competition.",
            "End with a shared celebration or unexpected prize connected to the adventure.",
        ],
    },
    "mistaken_identity": {
        "label": "Mistaken Identity",
        "rules": [
            "Someone or something is mistaken for the wrong person, creature, object, or sign.",
            "The confusion should create funny or curious complications, not fear.",
            "The child should uncover the truth by paying attention and asking kindly.",
            "The reveal should help characters understand each other better.",
        ],
    },
    "preparing_for_celebration": {
        "label": "Preparing for a Celebration",
        "rules": [
            "A magical celebration, show, feast, parade, or ceremony needs help getting ready.",
            "Something important should go wrong before the celebration can begin.",
            "The child should solve the problem through the chosen moral in action.",
            "End with one vivid celebration image that feels cosy and earned.",
        ],
    },
}

FIRST_PAGE_TIMEOUT_SECONDS = 30
# User-facing consistency target: if Gemini has not produced page 1
# quickly enough, return a deterministic page-1 fallback so Reader can open.
# The full story still completes in the normal background Gemini path.
FIRST_PAGE_SOFT_LIMIT_SECONDS = 18

# Background continuation is generated one page at a time so Reader polling
# receives each next page as soon as it is ready. This avoids the page-4
# stall where a later multi-page batch can fail and leave the story paused
# after pages 1-3, while preserving Page-1-first playback.
BACKGROUND_PAGE_BATCH_SIZE = 1

# Background continuation must not hang forever on one provider request.
# Page 1 remains on the existing fast path; this applies only to Pages 2+.
BACKGROUND_PAGE_TIMEOUT_SECONDS = 12
BACKGROUND_PAGE_MAX_ATTEMPTS = 2

# If all immediate continuation attempts for the next page fail (for example,
# Gemini returns HTTP 200 with empty response text), do not permanently strand
# an otherwise playable partial story. Retry the SAME next page after a short
# provider-cooldown delay before allowing the background task to pause.
#
# This applies only to Pages 2+ and does not alter the Page-1-first path.
BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS = 2
BACKGROUND_CONTINUATION_RECOVERY_DELAY_SECONDS = 1.5

# Story Worlds Canon remains source-led and dynamic, but page generation must
# stay economical for narration / Parent Voice. These are Canon-only controls:
# - semantic completion is checked periodically once a normal-length telling
#   should be approaching its ending;
# - the abnormal ceiling prevents an accidental runaway generation loop.
# The ceiling is NOT a writing target and must never be used to omit Canon.
CANON_DYNAMIC_COMPLETION_REVIEW_START_PAGE = 6
CANON_DYNAMIC_ABNORMAL_PAGE_LIMIT = 12

# Canon-only Story Worlds release. Folk Adventures stay implemented but are
# disabled by default until their rules/content layer is production-ready.
ENABLE_FOLK_ADVENTURES = os.getenv("ENABLE_FOLK_ADVENTURES", "false").strip().lower() in {"1", "true", "yes", "on"}


# story_id -> {pages shown: epoch} for timing in generation_trace (in-memory, bounded).
_PAGE_SHOWN_LOG: Dict[str, Dict[int, float]] = {}

class StoryService:
    def __init__(self, story_repo: StoryRepository, story_world_repo: Optional[StoryWorldRepository] = None):
        self.story_repo = story_repo
        self.story_world_repo = story_world_repo

        # Prefer config.py settings, but fall back directly to environment
        # variables so local .env loading issues do not silently disable Gemini.
        # Never print the API key itself.
        gemini_api_key = (getattr(settings, "gemini_api_key", "") or os.getenv("GEMINI_API_KEY", "")).strip()
        gemini_model = (getattr(settings, "gemini_model", "") or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")).strip()  # 2.5 Flash retires 1 Dec 2026

        if gemini_api_key:
            self.client = genai.Client(api_key=gemini_api_key)
            self.model_name = gemini_model
            # Backward-compatible truthiness guard used throughout this service.
            # Generation itself runs through self.client.models.
            self.model = self.model_name
        else:
            self.client = None
            self.model_name = None
            self.model = None

        print(
            "[CONFIG] Gemini status: "
            f"api_key_loaded={bool(gemini_api_key)} "
            f"model={self.model_name or 'not_configured'} "
            f"settings_key_loaded={bool(getattr(settings, 'gemini_api_key', ''))} "
            f"env_key_loaded={bool(os.getenv('GEMINI_API_KEY'))}"
        )
        print("[BUILD] StoryService canon_release_hardened continuation_recovery=20260814 multilingual_canon_validation=20260814 multilingual_canon_scene_fallback=20260814 multilingual_final_page_validation=20260814 canon_instruction_leak_guard=20260816 bedtime_quality_restore=20260816 canon_event_budget=20260816 canon_oxford_storytelling=20260816 canon_age_safety_law=20260816 natural_name_pronouns=20260816 page_boundary_dedupe=20260817 bedtime_elite_quality=20260819 plain_prose_guard=20260819 bedtime_author_voice_98=20260819 hidden_child_age=20260819 canon_page1_soft_pacing=20260820 canon_first_event_fidelity=20260820 canon_dynamic_pacing_cost_guard=20260820 narrative_progression_repetition=20260821 canon_full_event_completeness=20260821 natural_read_aloud_cadence=20260821 canon_fionn_name_cadence=20260822 canon_authorial_voice=20260822 bedtime_page_budget_guard=20260823 fixed_canon_pages_pilot=20260828 fixed_canon_runtime_bypass_disabled=20260830 canon_progression_review=20260830 canon_early_completion_review=20260830 canon_three_page_completion_floor=20260830 canon_narrative_breadth_floor=20260830 frozen_canon_master_foundation=20260830 story_world_canon_fail_closed=20260915 bedtime_age_0_1_2_calibration=20260902 spanish_bedtime_dialogue_guard=20260902")

    def _normalise_story_world_mode(self, request: GenerateStoryRequest) -> str:
        raw = str(getattr(request, 'storyWorldMode', '') or '').strip().lower()
        aliases = {
            'traditional_folk_tale': 'canon',
            'original_folk_story': 'canon',
            'canon': 'canon',
            'adapted_folk_tale': 'folk_adventure',
            'pillowtales_folk_adventure': 'folk_adventure',
            'folk_adventure': 'folk_adventure',
            'adapted': 'folk_adventure',
        }
        return aliases.get(raw, raw)

    def _is_canon_request(self, request: GenerateStoryRequest) -> bool:
        return self._normalise_story_world_mode(request) == 'canon'

    def _is_folk_adventure_request(self, request: GenerateStoryRequest) -> bool:
        return self._normalise_story_world_mode(request) == 'folk_adventure'


    def _moral_requested(self, request: GenerateStoryRequest) -> bool:
        raw = str(getattr(request, 'moral', '') or '').strip().lower()
        return raw not in {'', 'none', 'no moral', 'no_moral', 'null', 'undefined'}

    def _standard_bedtime_moral_leak_reason(
        self,
        request: GenerateStoryRequest,
        *,
        title: str = "",
        pages: Optional[list[str]] = None,
    ) -> Optional[str]:
        """Reject direct selected-moral vocabulary in standard Bedtime prose.

        This is deliberately narrow and deterministic: it catches the exact
        selected moral supplied by the product (for example ``patience``)
        without trying to delete or rewrite prose after generation. The model
        must regenerate the affected page instead. Story Worlds / Living Worlds
        are intentionally untouched.
        """
        if (
            self._is_canon_request(request)
            or self._is_folk_adventure_request(request)
            or not self._moral_requested(request)
        ):
            return None

        moral = str(getattr(request, "moral", "") or "").strip().casefold()
        if not moral:
            return None

        # Product morals are short labels. Match the complete label so a moral
        # such as "patience" cannot leak into "Patience Petal" or explanatory
        # prose, while avoiding dangerous broad synonym deletion.
        escaped = re.escape(moral)
        if moral[0].isalnum() and moral[-1].isalnum():
            pattern = re.compile(rf"(?<!\w){escaped}(?!\w)", re.IGNORECASE)
        else:
            pattern = re.compile(escaped, re.IGNORECASE)

        if title and pattern.search(str(title)):
            return "moral_leak_in_title"
        # 2 Dec 2026 (c): Bedtime also catches close forms ("bravely" for bravery, "shared" for sharing).
        close = _v8mod.moral_close_forms(moral) if self._v8_applies(request) else []
        close_pattern = (re.compile(r"(?<!\w)(?:" + "|".join(re.escape(w) for w in close) + r")(?!\w)", re.IGNORECASE)
                         if close else None)
        for index, page in enumerate(pages or [], start=1):
            if pattern.search(str(page or "")):
                return f"moral_leak_in_page_{index}"
            if close_pattern and close_pattern.search(str(page or "")):
                return f"moral_close_form_in_page_{index}"
        return None

    def _select_living_world_episode_seed(self, request: GenerateStoryRequest, context: Optional[dict] = None) -> Optional[dict]:
        """Select and cache one continuity seed locally for the full request.

        This adds no model call and therefore preserves the Page-1-first path.
        """
        context = context or self._resolve_story_world_context(request)
        if not context or context.get('mode') != 'folk_adventure':
            return None
        cached = context.get('living_world_episode_seed')
        if isinstance(cached, dict):
            return cached
        continuity = context.get('living_world_continuity') or {}
        content = continuity.get('content') if isinstance(continuity, dict) else {}
        content = content if isinstance(content, dict) else {}
        seeds = [seed for seed in (content.get('story_seeds') or []) if isinstance(seed, dict)]
        selected = random.choice(seeds) if seeds else None
        context['living_world_episode_seed'] = selected
        return selected

    def _living_world_prompt_payload(self, request: GenerateStoryRequest) -> dict:
        context = self._resolve_story_world_context(request) or {}
        source_canon = context.get('source_canon') or {}
        continuity = context.get('living_world_continuity') or {}
        episode_seed = self._select_living_world_episode_seed(request, context)
        return {
            'source_canon_version': source_canon.get('version'),
            'source_canon': source_canon.get('content') or {},
            'continuity_version': continuity.get('version'),
            'living_world_continuity': continuity.get('content') or {},
            'selected_episode_seed': episode_seed or {},
        }

    def _resolve_story_world_context(self, request: GenerateStoryRequest) -> Optional[dict]:
        """Resolve and cache one stable Story World context per request."""
        slug = str(getattr(request, 'storyWorldSlug', '') or '').strip().lower()
        mode = self._normalise_story_world_mode(request)
        if not slug or not mode:
            return None

        if mode == 'folk_adventure' and not ENABLE_FOLK_ADVENTURES:
            raise HTTPException(
                status_code=404,
                detail='PillowTales Folk Adventures are not enabled in this release',
            )

        cached = getattr(request, '_pillowtales_story_world_context', None)
        if isinstance(cached, dict):
            cached_world = cached.get('world') or {}
            if str(cached_world.get('slug') or '').strip().lower() == slug and cached.get('mode') == mode:
                return cached

        if not self.story_world_repo:
            raise HTTPException(status_code=500, detail='Story World repository is not configured')

        context = self.story_world_repo.get_generation_context(
            slug=slug,
            language_code=request.storyLanguageCode,
            age=self._safe_child_age(request.age),
            mode=mode,
            audience=self._story_world_audience(request),
        )
        if not context or not context.get('prompt_pack'):
            raise HTTPException(status_code=404, detail='Published Story World prompt pack not found')

        canon_stories = context.get('canon_stories') or []
        requested_anchor_slug = str(getattr(request, 'storyWorldAnchorSlug', '') or '').strip().lower()

        if requested_anchor_slug:
            selected_anchor = next(
                (row for row in canon_stories if str(row.get('slug') or '').strip().lower() == requested_anchor_slug),
                None,
            )
            if not selected_anchor:
                raise HTTPException(
                    status_code=409,
                    detail='Selected folklore story is not available for this child age or Story World',
                )
            if mode == 'folk_adventure':
                if not bool(selected_anchor.get('living_world_expansion_allowed')):
                    raise HTTPException(
                        status_code=409,
                        detail='Selected folklore story is not available for PillowTales Folk Adventure',
                    )
                generation_rules = selected_anchor.get('generation_rules') or {}
                folk_rules = generation_rules.get('folk_adventure') if isinstance(generation_rules, dict) else None
                if isinstance(folk_rules, dict) and folk_rules.get('allowed') is False:
                    raise HTTPException(
                        status_code=409,
                        detail='Selected folklore story is not available for PillowTales Folk Adventure',
                    )
            context['anchor'] = selected_anchor
        elif canon_stories:
            eligible_rows = canon_stories
            if mode == 'folk_adventure':
                eligible_rows = []
                for row in canon_stories:
                    if not bool(row.get('living_world_expansion_allowed')):
                        continue
                    generation_rules = row.get('generation_rules') or {}
                    folk_rules = generation_rules.get('folk_adventure') if isinstance(generation_rules, dict) else None
                    if isinstance(folk_rules, dict) and folk_rules.get('allowed') is False:
                        continue
                    eligible_rows.append(row)
            if eligible_rows:
                context['anchor'] = random.choice(eligible_rows)
            elif mode == 'canon':
                raise HTTPException(status_code=409, detail='No published original folk story is available for this age')
            else:
                raise HTTPException(status_code=409, detail='No published Folk Adventure source is available for this age')
        elif mode == 'canon':
            raise HTTPException(status_code=409, detail='No published original folk story is available for this age')
        else:
            raise HTTPException(status_code=409, detail='No published Folk Adventure source is available for this age')

        context['mode'] = mode
        if mode == 'folk_adventure':
            seed = self._select_living_world_episode_seed(request, context)
            print(
                "[STORY_WORLD_CONTEXT] "
                f"mode={mode} slug={slug} "
                f"source_canon_loaded={bool(context.get('source_canon'))} "
                f"continuity_loaded={bool(context.get('living_world_continuity'))} "
                f"episode_seed={str((seed or {}).get('title') or '')!r}"
            )
        try:
            setattr(request, '_pillowtales_story_world_context', context)
        except Exception:
            pass
        return context

    @staticmethod
    def _canon_value(anchor: dict, *keys: str, default: Any = None) -> Any:
        """Read Canon values from the actual Story World record shape.

        Canon story columns live at the top level, while detailed enforcement
        data is stored inside generation_rules. Older records may also carry a
        content object, so keep that as a backward-compatible fallback.
        """
        containers = [anchor]
        generation_rules = anchor.get('generation_rules')
        if isinstance(generation_rules, dict):
            containers.append(generation_rules)
        content = anchor.get('content')
        if isinstance(content, dict):
            containers.append(content)

        for container in containers:
            for key in keys:
                value = container.get(key)
                if value not in (None, '', [], {}):
                    return value
        return default

    @staticmethod
    def _canon_display_title(anchor: dict) -> str:
        """Return the published title for the requested generation language.

        The repository attaches the selected catalogue translation as
        ``_story_translation``. Only the display title is localised here;
        authoritative Canon characters, events, locations and generation rules
        remain on the base Canon record.
        """
        translation = anchor.get('_story_translation')
        if isinstance(translation, dict):
            translated_title = str(translation.get('title') or '').strip()
            if translated_title:
                return translated_title

        return str(
            StoryService._canon_value(
                anchor,
                'title',
                'official_title',
                'canonical_title',
                default='Original Folk Story',
            )
        )

    def _fixed_canon_story(self, request: GenerateStoryRequest) -> Optional[dict]:
        """Return stored immutable Canon pages when a frozen master is present.

        Story World originals are editorial content, not plots to reconstruct at
        runtime. The selected published translation already arrives on the Canon
        anchor as ``_story_translation``. When that translation contains a
        non-empty ``pages`` array, return those pages exactly and let the existing
        fixed-Canon caller deliver the complete story immediately.

        During migration, Canon records without approved stored pages deliberately
        fall through to the existing dynamic path. Once every Story World has an
        approved frozen master/adaptation set, that legacy fallback can be removed
        and missing fixed content should fail closed. Standard Bedtime Stories are
        unaffected because this helper only handles Canon Story World requests.
        """
        context = self._resolve_story_world_context(request)
        if not context or context.get('mode') != 'canon':
            return None

        anchor = context.get('anchor') or {}
        generation_rules = anchor.get('generation_rules') or {}
        governed_frozen_master = (
            isinstance(generation_rules, dict)
            and generation_rules.get('canon_frozen') is True
            and generation_rules.get('master_status') == 'approved_frozen_master'
            and generation_rules.get('runtime_story_generation_allowed') is False
        )

        if governed_frozen_master:
            adaptation = anchor.get('_story_adaptation')
            if anchor.get('_story_adaptation_match_count') != 1 or not isinstance(adaptation, dict):
                return None
            delivery = adaptation
        else:
            translation = anchor.get('_story_translation')
            if not isinstance(translation, dict):
                return None
            delivery = translation

        stored_pages = delivery.get('pages')
        if not isinstance(stored_pages, list) or not stored_pages:
            return None

        pages: list[str] = []
        for page in stored_pages:
            if not isinstance(page, str) or not page.strip():
                raise HTTPException(
                    status_code=500,
                    detail='Published canonical story contains invalid fixed pages',
                )
            # Do not post-process or rewrite frozen Canon prose here. The stored
            # editorial text is authoritative; only trim transport whitespace.
            pages.append(page.strip())

        return {
            'title': self._canon_display_title(anchor),
            'pages': pages,
            'anchor_slug': str(anchor.get('slug') or '').strip().lower(),
            'version': delivery.get('version'),
            'language_code': delivery.get('language_code'),
        }

    def _canon_contract(self, request: GenerateStoryRequest) -> dict:
        context = self._resolve_story_world_context(request)
        if not context or context.get('mode') != 'canon':
            return {}
        anchor = context.get('anchor') or {}
        title = self._canon_display_title(anchor)
        return {
            'title': str(title),
            'overview': self._canon_value(anchor, 'overview', 'synopsis', 'summary', 'canonical_summary', default=''),
            'historical_context': self._canon_value(anchor, 'historical_context', 'source_context', 'tradition_context', default=''),
            'characters': self._canon_value(anchor, 'main_characters', 'characters', 'required_characters', 'principal_characters', default=[]),
            'locations': self._canon_value(anchor, 'locations', 'required_locations', default=[]),
            'required_scenes': self._canon_value(anchor, 'required_scenes', 'scenes', 'scene_sequence', default=[]),
            'required_events': self._canon_value(anchor, 'required_events', 'events', 'event_sequence', default=[]),
            'required_event_order': self._canon_value(anchor, 'required_event_order', 'event_order', default=[]),
            'forbidden_additions': self._canon_value(anchor, 'forbidden_additions', 'forbidden_changes', 'prohibited_inventions', default=[]),
            'allowed_embellishments': self._canon_value(anchor, 'allowed_embellishments', 'permitted_adaptations', default=[]),
            'child_insertion_rules': self._canon_value(anchor, 'child_insertion_rules', 'child_role', default=[]),
            'ending_rules': self._canon_value(anchor, 'required_ending', 'ending_rules', 'canonical_ending', 'ending', default=''),
            'validation_rules': self._canon_value(anchor, 'validation_rules', 'canon_validation', default=[]),
            'bedtime_adaptation': self._canon_value(anchor, 'bedtime_adaptation', default=''),
        }

    def _folk_adventure_contract(self, request: GenerateStoryRequest) -> dict:
        """Return the selected folklore source as an expansion contract.

        Folk Adventure is creative, but it must exist because the selected
        folklore source exists. The same request-level Story World context is
        reused for Page 1, Pages 2-7, retries and metadata persistence.
        """
        context = self._resolve_story_world_context(request)
        if not context or context.get('mode') != 'folk_adventure':
            return {}
        anchor = context.get('anchor') or {}
        generation_rules = anchor.get('generation_rules') or {}
        folk_rules = generation_rules.get('folk_adventure') or {}

        return {
            'source_title': str(anchor.get('title') or ''),
            'source_slug': str(anchor.get('slug') or ''),
            'summary': anchor.get('summary') or '',
            'characters': anchor.get('main_characters') or [],
            'locations': anchor.get('locations') or [],
            'creatures': anchor.get('creatures') or [],
            'core_values': anchor.get('core_values') or [],
            'protected_facts': folk_rules.get('protected_facts') or [],
            'valid_timeframes': folk_rules.get('valid_timeframes') or [],
            'valid_entry_points': folk_rules.get('valid_entry_points') or [],
            'expandable_consequences': folk_rules.get('expandable_consequences') or [],
            'forbidden_contradictions': folk_rules.get('forbidden_contradictions') or [],
            'allowed': folk_rules.get('allowed', True),
        }

    def _folk_adventure_contract_block(self, request: GenerateStoryRequest) -> str:
        contract = self._folk_adventure_contract(request)
        if not contract:
            return ''
        payload = json.dumps(contract, ensure_ascii=False, separators=(',', ':'))
        return f"""FOLK ADVENTURE SOURCE CONTRACT — AUTHORITATIVE:
{payload}

SOURCE DEPENDENCY RULES:
- This is a new Living World episode, not a retelling and not a repair of the legend.
- Preserve all protected facts and forbidden contradictions.
- The selected source is historical foundation and identity; it is not a compulsory plot template.
- Legendary characters may lead the episode when compatible with Source Canon.
- The listening child is not a character in Living World episodes. The child's name may appear only in the brief external Page 1 bedtime invitation; once the episode begins, do not insert, address, describe, or refer to the listener inside the plot.
- Do not invent a missing, forgotten, corrected, repaired, recovered, secret, or alternative part of the recorded legend.
- Never make any new character responsible for completing or correcting canon.
- Protected names retain exact spelling, accents, spacing and capitalisation.
- Pronunciation guidance changes narration only, never written spelling.
"""

    def _canon_contract_block(self, request: GenerateStoryRequest) -> str:
        contract = self._canon_contract(request)
        if not contract:
            return ''

        # Canon-only name cadence for stories where Fionn mac Cumhaill is the
        # lead protected character. This preserves the established PillowTales
        # rule without touching standard Bedtime Stories or other Canon names.
        characters = contract.get('characters') or []
        first_character_name = ''
        if isinstance(characters, list) and characters:
            first_character = characters[0]
            if isinstance(first_character, dict):
                first_character_name = str(first_character.get('name') or '').strip()
            else:
                first_character_name = str(first_character or '').strip()

        fionn_name_usage = ''
        if first_character_name == 'Fionn mac Cumhaill':
            fionn_name_usage = """
FIONN NAME CADENCE — CANON-SPECIFIC:
- On Page 1, introduce him once as Fionn mac Cumhaill.
- After that introduction, use Fionn or a natural pronoun through the middle pages whenever identity is clear.
- Do not keep repeating Fionn mac Cumhaill in the body of the story.
- On the final page, Fionn mac Cumhaill may be used once again for clear closing emphasis; otherwise Fionn is preferred.
- Never use Finn or any other spelling/variant.
"""

        payload = json.dumps(contract, ensure_ascii=False, separators=(',', ':'))
        return f"""CANON SOURCE OF TRUTH — AUTHORITATIVE:
{payload}

{fionn_name_usage}
CANON AUTHORITY RULES:
- Retell this record. Do not create a new plot inspired by it.
- Preserve the exact canonical title, characters, locations, events, sequence and ending.
- Any Canon character or location marked protected=true is immutable display text. Use its stored spelling, accents, spacing and capitalisation exactly every time it appears.
- Never anglicise, translate, simplify, modernise, respell, de-accent or change the capitalisation of a protected Canon name.
- A shortened reference is allowed only when it is an exact component of the protected stored name (for example, Fionn from Fionn mac Cumhaill). Never substitute a different variant such as Finn.
- Pronunciation guidance affects narration only; it must never change the written story spelling.
- Do not invent objects, quests, morals, motivations, titles, villains, helpers, solutions or endings.
- Ignore the parent's theme and moral as plot instructions.
- The listening child must remain completely outside the Canon story.
- Do not mention the child's name anywhere in the generated story prose.
- Do not address, describe or refer to the listening child in the opening, body, ending, epilogue, dialogue, framing device or bedtime outro.
- Do not invent a parent, grown-up, narrator or storyteller speaking to the listening child.
- Only canonical characters may appear or participate in the story.
- Personalisation may affect age-appropriate vocabulary, sentence complexity, pacing, intensity, length and bedtime tone only. It must not insert the listening child into the prose.
- These rules override child_insertion_rules for Original Folk Stories. Canon stories never include the listening child.
- Bedtime-safe connective details may clarify a canonical departure without changing it: when someone leaves home, family, guardians or companions for an extended journey, do not accidentally imply an unexplained disappearance if the source permits a brief acknowledgement, farewell, permission, witnessed departure or equivalent reassurance.
- Such connective detail must never change the canonical decision, event, relationship, consequence or ending.
- Improve only age clarity, dialogue, pacing, warmth and bedtime readability.
- When a general creative rule conflicts with canon, canon wins.
"""

    def _story_world_audience(self, request: GenerateStoryRequest) -> str:
        """Story Worlds audience is explicit and independent of Bedtime Stories profile age."""
        raw = str(getattr(request, 'storyWorldAudience', '') or '').strip().lower()
        if raw in {'child', 'teen', '16_plus'}:
            return raw
        return 'child'

    def _story_world_age_band(self, request: GenerateStoryRequest) -> str:
        """Resolve the authoritative Story Worlds audience band.

        Exact child age remains compatible with the existing request contract,
        but Story Worlds storytelling policy is selected from fixed production
        bands. Standard Bedtime Stories do not use this resolver.
        """
        audience = self._story_world_audience(request)
        if audience == '16_plus':
            return '16+'
        if audience == 'teen':
            return '13-15'

        child_age = self._safe_child_age(request.age)
        if child_age <= 4:
            return '0-4'
        if child_age <= 6:
            return '5-6'
        if child_age <= 8:
            return '7-8'
        if child_age <= 10:
            return '9-10'
        return '11-12'

    def _story_world_audience_block(self, request: GenerateStoryRequest) -> str:
        if not str(getattr(request, 'storyWorldSlug', '') or '').strip():
            return ''
        audience = self._story_world_audience(request)
        if audience == '16_plus':
            return """STORY WORLDS AUDIENCE — 16+:
- Tell the story for an older teen/adult listener using natural, sophisticated read-aloud prose.
- For Canon, give the fullest faithful traditional telling supported by the protected source record.
- Do not soften or omit a protected death, betrayal, conflict, frightening supernatural element, difficult consequence or traditional ending merely because it is dark.
- Do not add gore, sexual detail, cruelty, violence or other mature material that is not required by Canon. Fuller means more faithful and less sanitised, never more graphic for its own sake.
- Canon still controls every event, relationship, cause, consequence and ending.
- The listening child/person must remain outside Canon prose."""
        if audience == 'teen':
            return """STORY WORLDS AUDIENCE — 13-15:
- Use confident young-teen storytelling with richer vocabulary, more inference, stronger atmosphere and fuller scene development.
- Preserve difficult Canon events and consequences when required, with substantially less softening than the child editions.
- Keep descriptions non-graphic and do not add mature material that is absent from Canon.
- Canon still controls every event, relationship, cause, consequence and ending."""
        return f"""STORY WORLDS AUDIENCE — CHILD:
- Use the selected listener age ({self._safe_child_age(request.age)}) for Oxford-inspired vocabulary, sentence structure, dialogue, pacing and intensity.
- Preserve Canon facts and required events while expressing difficult material in an age-appropriate, non-graphic way."""

    def _story_world_prompt_block(self, request: GenerateStoryRequest) -> str:
        context = self._resolve_story_world_context(request)
        if not context:
            return ''

        world = context['world']
        prompt_pack = context.get('prompt_pack') or {}
        story_dna = context.get('story_dna') or {}
        editorial = context.get('editorial_bible') or {}
        anchor = context.get('anchor') or {}
        mode = context.get('mode')

        pack_content = json.dumps(prompt_pack.get('content') or {}, ensure_ascii=False, separators=(',', ':'))
        dna_content = json.dumps(story_dna.get('content') or {}, ensure_ascii=False, separators=(',', ':'))
        editorial_content = json.dumps(editorial.get('content') or {}, ensure_ascii=False, separators=(',', ':'))
        anchor_content = json.dumps(anchor, ensure_ascii=False, separators=(',', ':'))

        if mode == 'canon':
            return f"""STORY WORLD CONTEXT — CANON ENGINE:
- Story World slug: {world.get('slug')}
- Story World category: {world.get('category')}
- Prompt pack version: {prompt_pack.get('version')}

{self._story_world_audience_block(request)}

{self._canon_contract_block(request)}

STORY WORLD DNA — STYLE ONLY:
{dna_content}

EDITORIAL AND CULTURAL BOUNDARIES:
{editorial_content}

CANON LAYERING RULE:
- Canon controls facts, order and ending.
- Story DNA controls voice and atmosphere only.
- Parent theme, parent moral, random opening seeds and invented plot engines are disabled.
"""

        living_payload = self._living_world_prompt_payload(request)
        living_content = living_payload.get('living_world_continuity') or {}
        anti_generic = living_content.get('anti_generic_failures') or []
        quality_contract = living_content.get('episode_quality_contract') or []
        transplant_test = living_content.get('transplant_test') or ''
        protagonist_rule = (
            "Use an established legendary, recurring, or continuity-approved world character as protagonist. "
            "The listening child remains entirely outside the episode."
        )
        return f"""STORY WORLD CONTEXT — LIVING WORLD ENGINE:
- Story World slug: {world.get('slug')}
- Story World category: {world.get('category')}
- Story World type: {world.get('world_type')}
- Prompt pack version: {prompt_pack.get('version')}

{self._story_world_audience_block(request)}

MODE: PILLOWTALES LIVING WORLD
- Create a new episode inside this continuing Story World.
- {protagonist_rule}
- The only listener-facing material allowed is a brief external Page 1 bedtime invitation. The actual episode must begin inside the selected Story World, not in the listener's bedroom, imagination, dream, beach, home, or ordinary life.
- Do not frame the episode as a symbolic memory of the country.
- No parent-selected moral or parent-selected theme drives this mode.
- Begin with an active world-specific situation involving a place, character, institution, creature, conflict, discovery or event from continuity.
- The selected folklore anchor protects identity and supplies foundations; it does not force the child into the plot.

{self._folk_adventure_contract_block(request)}

PROTECTED SOURCE CANON — WORLD LEVEL:
{json.dumps(living_payload.get('source_canon') or {}, ensure_ascii=False, separators=(',', ':'))}

PILLOWTALES LIVING WORLD CONTINUITY — AUTHORITATIVE FOR NEW EPISODES:
{json.dumps(living_content, ensure_ascii=False, separators=(',', ':'))}

SELECTED EPISODE SEED — USE AS THE PRIMARY PREMISE:
{json.dumps(living_payload.get('selected_episode_seed') or {}, ensure_ascii=False, separators=(',', ':'))}

SELECTED FOLKLORE SOURCE RECORD — PROTECTED FOUNDATION:
{anchor_content}

COMPILED STORY WORLD PROMPT PACK:
{pack_content}

STORY WORLD DNA:
{dna_content}

EDITORIAL AND CULTURAL BOUNDARIES:
{editorial_content}

LIVING WORLD HARD RULES:
- The listening child may appear only in the brief external Page 1 bedtime invitation. The child MUST NOT appear in the episode title, plot narration, dialogue, dream, memory, cameo, witness role, helper role, solution, climax, or ending.
- The protagonist must be an established legendary, recurring, or continuity-approved world character.
- The story must materially use this world's continuity, geography, characters, powers or institutions.
- The selected episode seed controls the central premise unless it conflicts with Source Canon.
- Do not use whispers, humming shells, shimmering fragments, forgotten memories, lost wishes, glowing clues, arbitrary portals or generic magical objects as the plot engine.
- Do not turn Ireland or another world into a vague memory, feeling or symbol.
- Do not solve the plot with gentleness, kindness or another moral unless the events naturally require that choice; no moral is requested here.
- Magic may create possibilities or complications but must not automatically solve the problem.
- WORLD ISOLATION: use only the selected Story World's canon, continuity, characters, places, powers and institutions. Never import another Story World's identity.
- LANGUAGE ISOLATION: all ordinary narration, dialogue, descriptions and non-protected invented labels must be natural {SUPPORTED_LANGUAGES.get(request.storyLanguageCode, 'English')}. Do not expose English database prose verbatim merely because source data is stored in English.
- Protected cultural names and protected proper nouns keep their exact stored spelling. Descriptive or PillowTales-invented place labels that are not protected proper names should be translated naturally and consistently into the requested story language.
- Transplant Test: {transplant_test}
- Explicit anti-generic failures: {json.dumps(anti_generic, ensure_ascii=False)}
- Episode quality contract: {json.dumps(quality_contract, ensure_ascii=False)}
"""

    def get_story_world_generation_metadata(self, request: GenerateStoryRequest) -> dict:
        context = self._resolve_story_world_context(request)
        if not context:
            return {}
        prompt_pack = context.get('prompt_pack') or {}
        anchor = context.get('anchor') or {}
        return {
            'story_world_slug': context['world'].get('slug'),
            'story_world_mode': context.get('mode'),
            'story_world_anchor_slug': anchor.get('slug'),
            'story_world_anchor_title': (
                self._canon_display_title(anchor)
                if context.get('mode') == 'canon'
                else anchor.get('title')
            ),
            'story_world_prompt_pack_version': prompt_pack.get('version'),
        }

    def get_story_world_artwork_for_saved_story(self, story: dict) -> Optional[dict]:
        """Resolve Canon artwork for an already-saved Story World story.

        Called only by the dedicated artwork endpoint. It is deliberately kept
        out of /stories/{id} and all narration/text polling paths.
        """
        if not self.story_world_repo or not isinstance(story, dict):
            return None
        if str(story.get('story_world_mode') or '').strip().lower() != 'canon':
            return None

        world_slug = str(story.get('story_world_slug') or '').strip().lower()
        anchor_slug = str(story.get('story_world_anchor_slug') or '').strip().lower()
        if not world_slug or not anchor_slug:
            return None

        return self.story_world_repo.get_canon_story_artwork(world_slug, anchor_slug)

    def _json_generation_config(
        self,
        response_schema: Optional[dict] = None,
        max_output_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
    ) -> types.GenerateContentConfig:
        """Create a Gemini JSON-mode config for the google.genai SDK.

        response_mime_type keeps output biased toward JSON. response_json_schema
        supplies the exact JSON schema used by the story and metadata calls.
        max_output_tokens is set per call so the speed-critical Page 1 path has
        enough room without changing the Page-1-first reader flow.
        """
        kwargs: Dict[str, Any] = {
            "response_mime_type": "application/json",
            # PillowTales needs fast, complete JSON rather than long internal reasoning.
            # Gemini 2.5 Flash otherwise spends much of the output budget on thinking,
            # which can truncate Page 1 and delay every continuation page.
            # Only the background story-plan call opts into thinking (or the
            # pages role via GEMINI_PAGES_THINKING_BUDGET).
            "thinking_config": types.ThinkingConfig(thinking_budget=int(thinking_budget or 0)),
        }
        if thinking_budget == -1:
            # Model's own default thinking (used for newer models that reject a budget).
            kwargs.pop("thinking_config", None)
        if max_output_tokens:
            kwargs["max_output_tokens"] = max_output_tokens
        if response_schema:
            kwargs["response_json_schema"] = response_schema
        return types.GenerateContentConfig(**kwargs)

    def _story_response_schema(self, page_count: int, include_title: bool = False) -> dict:
        properties: Dict[str, Any] = {
            "pages": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": page_count,
                "maxItems": page_count,
            }
        }
        required = ["pages"]
        if include_title:
            properties = {"title": {"type": "string"}, **properties}
            required.insert(0, "title")
        return {
            "type": "object",
            "properties": properties,
            "required": required,
        }

    def _metadata_response_schema(self) -> dict:
        return {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                "characters": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "description": {"type": "string"},
                            "role": {"type": "string"},
                        },
                        "required": ["name", "description", "role"],
                    },
                },
                "setting": {"type": "string"},
            },
            "required": ["summary", "characters", "setting"],
        }

    def _canon_continuation_review_response_schema(self) -> dict:
        """Structured Canon-only review for one continuation page."""
        boolean_fields = {
            "advances_canon": {"type": "boolean"},
            "next_required_event_respected": {"type": "boolean"},
            "no_completed_event_repeated": {"type": "boolean"},
            "no_semantic_recap": {"type": "boolean"},
            "required_event_order_preserved": {"type": "boolean"},
            "no_invented_canon": {"type": "boolean"},
            "narrative_pacing_preserved": {"type": "boolean"},
        }
        return {
            "type": "object",
            "properties": {
                **boolean_fields,
                "reason": {"type": "string"},
                "required_changes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 6,
                },
            },
            "required": [*boolean_fields.keys(), "reason", "required_changes"],
        }

    def _ending_review_response_schema(self, include_moral: bool = True) -> dict:
        """Structured semantic review for the final page only."""
        boolean_fields = {
            "resolves_opening_promise": {"type": "boolean"},
            "resolves_main_problem": {"type": "boolean"},
            "closes_meaningful_open_threads": {"type": "boolean"},
            "emotional_payoff_complete": {"type": "boolean"},
            "callback_earned": {"type": "boolean"},
            "no_new_plot": {"type": "boolean"},
            "ending_feels_earned": {"type": "boolean"},
            "satisfying_ending": {"type": "boolean"},
        }
        if include_moral:
            boolean_fields["moral_visible_through_action"] = {"type": "boolean"}
            boolean_fields["moral_not_explained"] = {"type": "boolean"}
        return {
            "type": "object",
            "properties": {
                **boolean_fields,
                "reason": {"type": "string"},
                "required_changes": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            },
            "required": [*boolean_fields.keys(), "reason", "required_changes"],
        }

    def _canon_ending_review_response_schema(self) -> dict:
        """Structured semantic review for a Canon final page."""
        boolean_fields = {
            "canonical_ending_complete": {"type": "boolean"},
            "all_required_events_present": {"type": "boolean"},
            "required_final_events_present": {"type": "boolean"},
            "required_event_order_preserved": {"type": "boolean"},
            "canonical_characters_preserved": {"type": "boolean"},
            "audience_fidelity_preserved": {"type": "boolean"},
            "no_invented_resolution": {"type": "boolean"},
            "child_does_not_change_outcome": {"type": "boolean"},
            "no_unfinished_canon_event": {"type": "boolean"},
            "satisfying_canonical_close": {"type": "boolean"},
        }
        return {
            "type": "object",
            "properties": {
                **boolean_fields,
                "reason": {"type": "string"},
                "required_changes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 6,
                },
            },
            "required": [*boolean_fields.keys(), "reason", "required_changes"],
        }

    def _model_candidates(self) -> list[str]:
        """Return configured Gemini model plus safe fallbacks for transient deprecation/routing errors.

        This is only used when a model endpoint returns NOT_FOUND/404. The
        configured model remains first choice, so Render/local env settings
        still control normal production behaviour.
        """
        configured = (self.model_name or "").strip()
        candidates: list[str] = []
        ctx = _quality.GEN_CTX.get()
        for model in (
            _quality.SLOW_BACKUP_MODEL_CTX.get(),
            _quality.role_model(ctx[0] if ctx else None),
            configured,
            os.getenv("GEMINI_FALLBACK_MODEL", "").strip(),
            "gemini-3.6-flash",        # same price tier as 3.8 Flash (Nov 2026 price list)
            "gemini-3.5-flash-lite",   # what Google reroutes 2.5 Flash to from 1 Dec 2026
        ):
            if model and model not in candidates:
                candidates.append(model)
        return candidates

    def _generate_content_once_sync(
        self,
        model_name: str,
        prompt: str,
        response_schema: Optional[dict] = None,
        max_output_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
    ):
        return self.client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=self._json_generation_config(
                response_schema,
                max_output_tokens=max_output_tokens,
                thinking_budget=thinking_budget,
            ),
        )

    def _gen(self, role: str, request: Any = None):
        """A labelled Gemini caller for asyncio.to_thread: routes the call to the
        role's model (see story_quality model routing) and logs its tokens."""
        return functools.partial(self._generate_content_role_sync, role, request)

    def _generate_content_role_sync(self, role: str, request: Any, prompt: str, *args, **kwargs):
        token = _quality.GEN_CTX.set((role, request))
        try:
            return self._generate_content_sync(prompt, *args, **kwargs)
        finally:
            _quality.GEN_CTX.reset(token)

    def _generate_content_sync(
        self,
        prompt: str,
        response_schema: Optional[dict] = None,
        max_output_tokens: Optional[int] = None,
        thinking_budget: Optional[int] = None,
    ):
        """Generate content using google.genai, preferring structured JSON output.

        Falls back once without response_schema if the schema/config is rejected.
        If the configured model endpoint returns NOT_FOUND/404, try safe model
        fallbacks instead of leaving the story permanently partial.
        """
        if not self.client or not self.model_name:
            raise ValueError("Gemini client is not configured")

        ctx = _quality.GEN_CTX.get()
        role = ctx[0] if ctx else None
        routed_model = _quality.SLOW_BACKUP_MODEL_CTX.get() or _quality.role_model(role)
        requested_thinking = thinking_budget
        thinking_budget = _quality.role_thinking_budget(role, thinking_budget)
        if thinking_budget != requested_thinking and max_output_tokens:
            # Thinking tokens share the output limit: add room so pages are never truncated.
            max_output_tokens = int(max_output_tokens) + (thinking_budget if thinking_budget and thinking_budget > 0 else 4096)
        last_exc: Optional[Exception] = None
        fallback_from: Optional[str] = None
        for model_name in self._model_candidates():
            try:
                if model_name != self.model_name and model_name != routed_model:
                    print(f"[PERF] genai_model_fallback_try model={model_name}")
                try:
                    response = self._generate_content_once_sync(
                        model_name,
                        prompt,
                        response_schema,
                        max_output_tokens,
                        thinking_budget,
                    )
                except Exception as thinking_exc:
                    # Some newer models reject an explicit thinking budget; retry
                    # once with the model's own default thinking setting.
                    if "thinking" in str(thinking_exc).lower() and thinking_budget != -1:
                        print(f"[PERF] genai_thinking_config_rejected model={model_name} retrying_with_model_default")
                        response = self._generate_content_once_sync(
                            model_name, prompt, response_schema,
                            (int(max_output_tokens) + 4096) if max_output_tokens else None, -1,
                        )
                    else:
                        raise
                _quality.record_usage(role, model_name, response, fallback_from)
                return response
            except Exception as exc:
                last_exc = exc
                err = str(exc)
                is_not_found = "404" in err or "NOT_FOUND" in err or "not found" in err.lower() or "no longer available" in err.lower()

                # A role-specific model (e.g. GEMINI_PAGES_MODEL) that fails for
                # any reason falls back to the configured default model.
                if routed_model and model_name == routed_model and routed_model != (self.model_name or ""):
                    print(f"[PERF] genai_role_model_failed role={role} model={model_name} falling_back error={err[:200]}")
                    fallback_from = model_name
                    continue

                # If the schema/config was rejected, keep the existing one-shot
                # retry without schema. Do not waste the no-schema retry on a
                # missing model; try the next model candidate instead.
                if response_schema and not is_not_found:
                    print(f"[PERF] genai_schema_call_failed retrying_without_schema error={err[:200]}")
                    try:
                        response = self._generate_content_once_sync(
                            model_name,
                            prompt,
                            None,
                            max_output_tokens,
                            thinking_budget,
                        )
                        _quality.record_usage(role, model_name, response, fallback_from)
                        return response
                    except Exception as retry_exc:
                        last_exc = retry_exc
                        err = str(retry_exc)

                if is_not_found:
                    print(f"[PERF] genai_model_not_found model={model_name} trying_next error={err[:200]}")
                    continue

                # 12 Nov 2026: the main model itself failed (e.g. an outage). With 3.8 Flash as both the
                # default and the role model there is no older model behind it, so try the next safe model
                # (GEMINI_FALLBACK_MODEL, 3.6 Flash, 3.5 Flash-Lite) instead of stopping the story.
                if model_name in (routed_model, self.model_name):
                    print(f"[PERF] genai_main_model_failed model={model_name} trying_next error={err[:200]}")
                    fallback_from = fallback_from or model_name
                    continue

                raise

        raise last_exc or ValueError("Gemini generation failed for all model candidates")

    def _select_companion(self, request: GenerateStoryRequest, subscription: SubscriptionResponse) -> Optional[dict]:
        # V1 production focus: do not randomly introduce companions.
        # The frontend currently uses the PillowTales bear as the single visual anchor.
        # We still honour an explicit valid companionId from existing clients/backward compatibility,
        # but no longer auto-select a random companion when none is requested.
        if request.companionId and request.companionId in STORY_COMPANIONS:
            companion = STORY_COMPANIONS[request.companionId].copy()
            companion['id'] = request.companionId
            return companion
        return None

    def _localized_dict_value(self, value: Any, language_code: str, fallback: str = "") -> str:
        if isinstance(value, dict):
            lang = (language_code or "en").lower()[:2]
            return str(value.get(lang) or value.get("en") or fallback or "")
        return str(value or fallback or "")

    def _localized_companion(self, companion: Optional[dict], language_code: Optional[str]) -> Optional[dict]:
        if not companion:
            return None

        lang = (language_code or "en").lower()[:2]
        localized = companion.copy()
        localized["name"] = self._localized_dict_value(
            companion.get("name_i18n"),
            lang,
            companion.get("name", ""),
        )
        localized["description"] = self._localized_dict_value(
            companion.get("description_i18n"),
            lang,
            companion.get("description", ""),
        )
        return localized

    def _localized_theme_label(self, theme: Optional[str], language_code: Optional[str]) -> str:
        raw = str(theme or "").strip()
        if not raw:
            return raw

        lang = (language_code or "en").lower()[:2]
        key = raw.lower().replace("-", "_").replace(" ", "_")
        theme_labels = {
            "dragons": {"en": "dragons", "es": "dragones", "fr": "dragons", "de": "Drachen", "it": "draghi", "ja": "ドラゴン", "ar": "التنانين"},
            "space": {"en": "space", "es": "espacio", "fr": "espace", "de": "Weltraum", "it": "spazio", "ja": "宇宙", "ar": "الفضاء"},
            "animals": {"en": "animals", "es": "animales", "fr": "animaux", "de": "Tiere", "it": "animali", "ja": "動物", "ar": "الحيوانات"},
            "princess": {"en": "princess", "es": "princesa", "fr": "princesse", "de": "Prinzessin", "it": "principessa", "ja": "お姫さま", "ar": "الأميرة"},
            "adventure": {"en": "adventure", "es": "aventura", "fr": "aventure", "de": "Abenteuer", "it": "avventura", "ja": "冒険", "ar": "المغامرة"},
            "underwater": {"en": "underwater", "es": "bajo el agua", "fr": "sous l’eau", "de": "Unterwasserwelt", "it": "mondo sottomarino", "ja": "海の中", "ar": "تحت الماء"},
            "forest": {"en": "forest", "es": "bosque", "fr": "forêt", "de": "Wald", "it": "foresta", "ja": "森", "ar": "الغابة"},
            "magic": {"en": "magic", "es": "magia", "fr": "magie", "de": "Magie", "it": "magia", "ja": "魔法", "ar": "السحر"},
            "dinosaurs": {"en": "dinosaurs", "es": "dinosaurios", "fr": "dinosaures", "de": "Dinosaurier", "it": "dinosauri", "ja": "恐竜", "ar": "الديناصورات"},
            "superheroes": {"en": "superheroes", "es": "superhéroes", "fr": "super-héros", "de": "Superhelden", "it": "supereroi", "ja": "スーパーヒーロー", "ar": "الأبطال الخارقون"},
            "emotions": {"en": "emotions", "es": "emociones", "fr": "émotions", "de": "Gefühle", "it": "emozioni", "ja": "気持ち", "ar": "المشاعر"},
        }
        return theme_labels.get(key, {}).get(lang) or theme_labels.get(key, {}).get("en") or raw

    def _localized_relationship_label(self, relationship: Optional[str], language_code: Optional[str]) -> str:
        raw = str(relationship or "").strip()
        if not raw:
            return raw

        key = raw.lower().replace("-", "_").replace(" ", "_")
        lang = (language_code or "en").lower()[:2]
        relationship_labels = {
            "mother": {"en": "mother", "es": "madre", "fr": "mère", "de": "Mutter", "it": "mamma", "ja": "お母さん", "ar": "الأم"},
            "mum": {"en": "mum", "es": "mamá", "fr": "maman", "de": "Mama", "it": "mamma", "ja": "お母さん", "ar": "ماما"},
            "mom": {"en": "mum", "es": "mamá", "fr": "maman", "de": "Mama", "it": "mamma", "ja": "お母さん", "ar": "ماما"},
            "father": {"en": "father", "es": "padre", "fr": "père", "de": "Vater", "it": "papà", "ja": "お父さん", "ar": "الأب"},
            "dad": {"en": "dad", "es": "papá", "fr": "papa", "de": "Papa", "it": "papà", "ja": "お父さん", "ar": "بابا"},
            "sister": {"en": "sister", "es": "hermana", "fr": "sœur", "de": "Schwester", "it": "sorella", "ja": "姉妹", "ar": "الأخت"},
            "brother": {"en": "brother", "es": "hermano", "fr": "frère", "de": "Bruder", "it": "fratello", "ja": "兄弟", "ar": "الأخ"},
            "friend": {"en": "friend", "es": "amigo o amiga", "fr": "ami ou amie", "de": "Freund oder Freundin", "it": "amico o amica", "ja": "友だち", "ar": "صديق أو صديقة"},
            "cat": {"en": "cat", "es": "gato", "fr": "chat", "de": "Katze", "it": "gatto", "ja": "猫", "ar": "قطة"},
            "dog": {"en": "dog", "es": "perro", "fr": "chien", "de": "Hund", "it": "cane", "ja": "犬", "ar": "كلب"},
            "pet": {"en": "pet", "es": "mascota", "fr": "animal de compagnie", "de": "Haustier", "it": "animale domestico", "ja": "ペット", "ar": "حيوان أليف"},
        }
        return relationship_labels.get(key, {}).get(lang) or relationship_labels.get(key, {}).get("en") or raw

    def _no_companion_required_text(self, language_code: Optional[str]) -> str:
        return {
            "en": "No companion is required.",
            "es": "No hace falta incluir ningún compañero.",
            "fr": "Aucun compagnon n’est nécessaire.",
            "de": "Es muss kein Begleiter vorkommen.",
            "it": "Non è necessario includere un compagno.",
            "ja": "物語に相棒を登場させる必要はありません。",
            "ar": "لا حاجة إلى إضافة رفيق في القصة.",
        }.get((language_code or "en").lower()[:2], "No companion is required.")

    def _no_extra_characters_required_text(self, language_code: Optional[str]) -> str:
        return {
            "en": "No extra family members or friends are required.",
            "es": "No hace falta incluir familiares, amistades ni mascotas adicionales.",
            "fr": "Aucun membre de la famille, ami ou animal supplémentaire n’est nécessaire.",
            "de": "Es müssen keine zusätzlichen Familienmitglieder, Freunde oder Haustiere vorkommen.",
            "it": "Non è necessario includere altri familiari, amici o animali.",
            "ja": "家族や友だち、ペットを追加で登場させる必要はありません。",
            "ar": "لا حاجة إلى إضافة أفراد آخرين من العائلة أو الأصدقاء أو الحيوانات الأليفة.",
        }.get((language_code or "en").lower()[:2], "No extra family members or friends are required.")

    def _select_story_archetype(self) -> dict:
        """Choose a hidden weighted story archetype for plot variety.

        This is local, instant, and does not touch narration, chunking, or
        reader flow. The archetype is prompt guidance only.
        """
        keys = [item[0] for item in STORY_ARCHETYPE_WEIGHTS]
        weights = [item[1] for item in STORY_ARCHETYPE_WEIGHTS]
        selected_key = random.choices(keys, weights=weights, k=1)[0]
        return STORY_ARCHETYPE_INSTRUCTIONS[selected_key]

    def _story_archetype_block(self, archetype: Optional[dict]) -> str:
        if not archetype:
            return ""

        rules = archetype.get("rules") or []
        rule_lines = "\n".join(f"- {rule}" for rule in rules)
        label = archetype.get("label", "Story Archetype")
        return f"""SELECTED STORY ARCHETYPE:
- This story MUST primarily follow the "{label}" archetype.
- Use this archetype to shape the opening promise, middle obstacle, resolution, and final callback.
- Do not drift into the default pattern of finding a creature, helping it once, receiving a gift, and going home unless that is genuinely required by this archetype.
{rule_lines}
"""

    def _select_emotional_story_type(self) -> str:
        """Choose a hidden emotional driver for story diversity.

        Local only: no network call and no narration/chunking impact.
        """
        return random.choice(EMOTIONAL_STORY_TYPES)

    def _emotional_story_block(self, emotional_theme: Optional[str]) -> str:
        if not emotional_theme:
            return ""
        return f"""SELECTED EMOTIONAL ENGINE:
- The central emotional theme of this story should be: {emotional_theme}.
- The emotional journey should be more important than any magical object.
- If a magical item exists, it should support the relationship, choice, courage, kindness, or problem-solving arc rather than become the whole goal.
- The ending should primarily resolve an emotional need, promise, worry, friendship, misunderstanding, or act of courage rather than simply returning or fixing an object.
"""

    def _select_character_trait(self) -> str:
        """Choose a hidden character trait for story personality variety."""
        return random.choice(CHARACTER_TRAITS)

    def _personality_humour_block(
        self,
        character_trait: Optional[str],
        funny_quirk: Optional[str],
        age: Any,
    ) -> str:
        age_humour_instruction = self._age_humour_instruction(age)

        return f"""
CHARACTER ENGINE — PERSONALITY MUST CREATE BEHAVIOUR:
- Use this hidden personality tendency as inspiration, not as a label to announce: {character_trait}.
- A second character tendency available for inspiration is: {funny_quirk}. Do not force it into the story if it does not fit naturally.
- Give the protagonist or one important supporting character a recognisable way of approaching problems. Let the reader discover it through choices, dialogue, mistakes, observations, hesitation, or action.
- Let a lovable tendency sometimes help and sometimes make things harder. At least one harmless imperfect choice, mistaken assumption, or failed idea should arise naturally from character rather than being inserted only to satisfy plot structure.
- The protagonist must cause or significantly alter at least one important event through curiosity, choice, mistake, idea, or action. Do not let the child merely follow instructions from helper to helper.
- If an important supporting character recurs, give them a point of view or problem-solving instinct the child can begin to anticipate; do not manufacture identity from a random catchphrase, snack, costume, or decorative quirk.

HUMOUR — NATURAL, NOT ASSIGNED:
- Age-specific humour guidance: {age_humour_instruction}
- Let humour grow from personality, misunderstanding, expectation, dialogue, timing, world logic, or an unexpected consequence. Do not insert a preselected comic event simply because the story needs a joke.
- Prefer one genuinely memorable comic beat over several manufactured funny incidents. Humour may reveal character, affect the plot, or simply give the child and parent a moment of delight.
- Gentle physical comedy is allowed when harmless and age-appropriate. Avoid cruelty, humiliation, sarcasm aimed at a character, or frantic comedy that breaks the bedtime tone.
- If a behaviour, phrase, or object naturally becomes funny through repetition, let it return only when the new context adds anticipation, escalation, or payoff.

SHOW CHARACTER; DO NOT EXPLAIN IT:
- Never describe a character only as kind, brave, curious, funny, gentle, or clever. Make the reader infer personality from what the character actually does.
- Dialogue should sometimes be recognisable as that character's speech even without a dialogue tag.
- The ending should feel earned by the protagonist's choices, not by a personality label or narrator explanation.
"""



    def _safe_child_age(self, age: Any) -> int:
        """Return a bounded child age for prompt guidance only.

        This is deliberately local and prompt-only. It does not affect API
        contracts, page count, narration, polling, storage, or subscriptions.
        """
        try:
            parsed = int(age)
        except (TypeError, ValueError):
            parsed = 6
        return max(0, min(parsed, 12))

    def _oxford_inspired_age_profile_block(self, age: Any) -> str:
        """Internal age calibration inspired by Oxford Owl reading progression.

        This does not copy Oxford Reading Tree content or style. It is only a
        developmental guide for sentence length, vocabulary load, dialogue,
        plot complexity, emotional range, and humour. Prompt-only: no narration,
        chunking, polling, storage, subscriptions, or reader behaviour changes.
        """
        child_age = self._safe_child_age(age)

        if child_age <= 2:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 0-2:
- Reading/listening stage: earliest shared read-aloud and nursery-rhythm level.
- Sentence shape: very short, one idea per sentence, mostly 3-8 words.
- Vocabulary: almost entirely familiar concrete words, sounds, colours, animals, body actions, bedtime objects, and family words.
- Dialogue: minimal; short phrases only.
- Plot: one place, one tiny event, one comfort action.
- Emotion: happy, sad, sleepy, surprised, cosy. Show through cuddles, looking, reaching, hiding, or sounds.
- Humour: one visual or sound-based smile moment.
- New words: almost none; any new word must be obvious from context.
"""
        elif child_age <= 4:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 3-4:
- Reading/listening stage: early picture-book comprehension and simple patterned language.
- Sentence shape: short, clear sentences, usually 5-10 words, with occasional repetition.
- Vocabulary: familiar everyday words plus a few simple storybook words such as cosy, twinkle, whisper, surprise, or sparkle when concrete.
- Dialogue: short, direct lines that a young child can repeat.
- Plot: one clear place, one simple problem, one helper, one solution path.
- Emotion: happy, worried, scared, proud, kind, brave. Show through simple actions.
- Humour: obvious visual silliness, animal behaviour, wrong hats, funny sounds, or simple misunderstandings.
- New words: one or two only, supported by the sentence around them.
"""
        elif child_age <= 6:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 5-6:
- Reading/listening stage: Oxford Reading Tree Stage 5-7 inspired clarity, not a children's novel.
- The child should understand almost every sentence the first time they hear it.
- If story quality and reading level conflict, ALWAYS choose the lower reading level.
- Sentence shape: mostly 5-10 words. Use one clear idea per sentence.
- Vocabulary: everyday spoken words first. Prefer simple verbs: looked, saw, got, went, made, took, put, asked, tried, helped, shared, fixed.
- Use only a few richer story words in the whole story, not every page. Good examples: clue, promise, bridge, brave, patient, puzzled.
- Avoid poetic narration, literary adjectives, symbolic language, and abstract emotional phrases.
- Dialogue: short and plain. It should sound like real words a six-year-old can follow.
- Plot: one main goal, one main helper, one obstacle, and one simple first idea that may not work.
- Emotion: worried, shy, sad, brave, proud, patient. Show through small actions and simple dialogue.
- Humour: clear visual mishaps and simple misunderstandings that affect the plot.
- Parents should think: "This sounds simple and clear," not "This sounds beautifully written."
"""
        elif child_age <= 8:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 7-8:
- Reading/listening stage: confident early chapter-book feel while remaining bedtime clear.
- Sentence shape: varied but readable, usually 10-18 words.
- Vocabulary: richer but still child-friendly words such as pattern, narrow, secret, festival, invention, nervous, proud, practice, promise, clue.
- Dialogue: more frequent and characterful; characters may disagree gently, ask questions, or reveal motives.
- Plot: connected scenes, 2-3 clues or steps, a clear midpoint complication, and a child-led decision.
- Emotion: confused, jealous, nervous, determined, left out, responsible, relieved. Show through dialogue and choices.
- Humour: character habits, literal misunderstandings, over-serious helpers, or repeated funny behaviour with payoff.
- New words: welcome when useful, but action must stay easy to follow.
"""
        elif child_age <= 10:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 9-10:
- Reading/listening stage: richer middle-grade-style bedtime story with controlled complexity.
- Sentence shape: varied sentences, often 12-22 words, but never dense or adult.
- Vocabulary: allow more precise words such as investigate, tradition, responsibility, generous, cautious, suspicious, determined, solution.
- Dialogue: should reveal motives, pressure, uncertainty, or changing trust.
- Plot: one main thread with a small subplot or deeper choice when useful.
- Emotion: loyalty, guilt, fairness, pressure, confidence, regret, responsibility. Keep it hopeful and bedtime-safe.
- Humour: smarter situational humour, over-complicated plans, rules misunderstood, or formal traditions going wrong.
- New words: acceptable if they support story richness and do not slow comprehension.
"""
        else:
            profile = """OXFORD-INSPIRED AGE PROFILE — AGE 11-12:
- Reading/listening stage: upper-child storytelling with nuance, but still warm bedtime fiction.
- Sentence shape: fluent and varied, with longer sentences allowed when natural and clear.
- Vocabulary: richer words such as uncertainty, consequence, reluctant, contradiction, evidence, independence, forgiveness, thoughtful.
- Dialogue: more layered; characters can imply feelings without explaining everything.
- Plot: nuanced motives, a stronger mystery or choice, and clear consequences, but no grim or teen-focused themes.
- Emotion: uncertainty, responsibility, independence, loyalty, forgiveness, self-doubt, confidence.
- Humour: gentle wit, irony of rules, over-formality, or clever misunderstanding, never sarcasm or meanness.
- New words: richer vocabulary is allowed, but the story must still read aloud smoothly.
"""

        return profile + """
GENERAL OXFORD-INSPIRED CALIBRATION RULE:
- Use these profiles only as developmental guidance for language complexity.
- Do not copy or imitate Oxford Reading Tree stories, characters, wording, plots, or branded style.
- The story must remain original PillowTales bedtime fiction.
- Age should change more than vocabulary: it should change sentence rhythm, dialogue, plot load, emotional depth, humour, and how much the child must infer.
"""

    def _age_band_key(self, age: Any) -> str:
        child_age = self._safe_child_age(age)
        if child_age <= 2:
            return "0_2"
        if child_age <= 4:
            return "3_4"
        if child_age <= 6:
            return "5_6"
        if child_age <= 8:
            return "7_8"
        if child_age <= 10:
            return "9_10"
        return "11_12"

    def _seed_pool_for_age(self, age: Any) -> list[dict]:
        """Return opening seeds suitable for the child's age.

        Age-appropriate seeds reduce cognitive load for younger children by
        avoiding complex, faraway, multi-concept settings until older ages.
        """
        band = self._age_band_key(age)
        allowed = AGE_SEED_FAMILY_ALLOWLIST.get(band) or set()
        seeds = OPENING_SEED_FAMILIES if _quality.prompts_v5_enabled() else [
            seed for seed in OPENING_SEED_FAMILIES if not seed.get("v5")
        ]
        if not allowed:
            return seeds

        filtered = [seed for seed in seeds if seed.get("family") in allowed]
        return filtered or seeds

    def _age_humour_profile(self, age: Any) -> dict:
        return AGE_HUMOUR_PROFILES.get(self._age_band_key(age), AGE_HUMOUR_PROFILES["5_6"])

    def _select_age_funny_quirk(self, age: Any) -> str:
        profile = self._age_humour_profile(age)
        return random.choice(profile.get("quirks") or FUNNY_QUIRKS)

    def _select_age_plot_humour_event(self, age: Any) -> str:
        profile = self._age_humour_profile(age)
        return random.choice(profile.get("events") or PLOT_HUMOUR_EVENTS)

    def _age_humour_instruction(self, age: Any) -> str:
        profile = self._age_humour_profile(age)
        return profile.get("instruction") or "Use gentle bedtime-safe humour that moves the plot forward."

    def _age_readability_block(self, age: Any) -> str:
        """Oxford-inspired age guidance for readability and story complexity.

        This is guidance only. PillowTales stories are usually read aloud by a
        parent or narrator, so the rules focus on comprehension, vocabulary,
        sentence length, character count, and plot load rather than strict
        independent-reading schemes.
        """
        child_age = self._safe_child_age(age)

        if child_age <= 2:
            profile = """
AGE READABILITY ENGINE — AGE 0-2:
- Write for a baby or toddler being read to, not for independent reading.
- Use very simple, soothing language with familiar words.
- Most sentences should be 3-8 words.
- Use rhythm, repetition, sounds, colours, animals, bedtime routines, cuddles, and simple feelings.
- Use one clear setting only.
- Use one tiny event only.
- Use no more than 1 important helper character.
- Avoid mysteries, twists, clues, complex choices, busy worlds, or multiple locations.
- The story should feel like a calm sensory bedtime story.
"""
        elif child_age <= 4:
            profile = """
AGE READABILITY ENGINE — AGE 3-4:
- Use very clear early bedtime language.
- Most sentences should be 5-10 words.
- Use familiar words, simple actions, and obvious cause and effect.
- Use one small problem that is easy to understand.
- Use no more than 2 important characters.
- Avoid complicated mysteries, layered clues, subplots, or abstract emotional explanations.
- Repetition is good when it helps the child follow the story.
"""
        elif child_age <= 6:
            profile = """
AGE READABILITY ENGINE — AGE 5-6:
- Use simple early-reader adventure language that a tired six-year-old can follow.
- Most sentences should be 5-10 words. A longer sentence is allowed only if it is still very easy.
- One sentence should usually contain one action or one idea.
- Use familiar vocabulary first. Richer story words are allowed rarely, and only when meaning is obvious.
- Use one clear goal, one main helper, and one main obstacle.
- Use no more than 3 important characters.
- Funny moments should be visual and easy to understand.
- Do not introduce several new characters, places, objects, and problems on the same page.
- Avoid advanced, poetic, or abstract phrases such as "silent circus of clouds", "silver acrobats", "balanced on moonbeams", "belonged to the great Star Ringmaster", "the village had lost hope", or "the courage inside her heart".
- Avoid story language that sounds like age 8-10 fiction. This age needs clear, simple, concrete wording.
- If a sentence sounds beautiful but hard, rewrite it in plain words.
"""
        elif child_age <= 8:
            profile = """
AGE READABILITY ENGINE — AGE 7-8:
- Use confident child-friendly story language with clear adventure structure.
- Most sentences should be 10-18 words.
- Allow richer vocabulary, but keep the plot easy to track.
- Mysteries may include 2-3 clues, but each clue should be clearly connected.
- Use no more than 4 important characters.
- Emotional moments can be deeper, but should still be shown through actions and dialogue.
"""
        elif child_age <= 10:
            profile = """
AGE READABILITY ENGINE — AGE 9-10:
- Use richer language and stronger story arcs while keeping bedtime clarity.
- Most sentences should be 12-22 words.
- Allow small subplots, deeper choices, and more character motivation.
- Use no more than 5 important characters.
- The child can infer more, but the main goal must remain clear on every page.
- World-building can be more detailed, but must not obscure the story goal.
"""
        else:
            profile = """
AGE READABILITY ENGINE — AGE 11-12:
- Use more sophisticated language, layered feelings, and stronger adventure structure.
- Sentences may be longer when clear and natural.
- Allow more nuanced emotions, motives, and choices.
- Use no more than 5 important characters.
- The story may include a more intricate mystery or challenge, but the reader must never lose the main thread.
- Keep the tone bedtime-safe rather than childish or patronising.
"""

        return profile + """
GENERAL AGE RULE:
- Match the story to the child's age, not to a single default style.
- Younger children need clarity, repetition, and fewer moving parts.
- Older children can handle richer language and deeper emotion, but still need a clear story goal.
"""


    def _age_vocabulary_block(self, age: Any) -> str:
        """Oxford Reading Tree-inspired vocabulary and sentence rhythm guidance.

        This is prompt-only. It does not affect narration, chunking, polling,
        page count, storage, subscriptions, or reader behaviour.
        """
        child_age = self._safe_child_age(age)

        if child_age <= 2:
            profile = """
AGE VOCABULARY ENGINE — AGE 0-2:
- Use mostly first words and high-frequency concrete words: mum, dad, bed, bear, ball, duck, dog, cat, tree, moon, star, cup, hat, home, up, down, in, out, go, see, look, help, hug, sleep.
- Use repeated short phrases and predictable rhythm.
- Prefer sound words and sensory words: pop, splash, tap, hush, warm, soft, big, small.
- Avoid storybook vocabulary that requires explanation: mysterious, ancient, enormous, invisible, discover, adventure, responsibility, promise, courage, patient.
- Avoid figurative language, symbolic lessons, complex magic rules, and abstract feelings.
- Word budget: about 98% familiar words, 2% new words at most.
- Sentence rhythm: very short sentences, one idea per sentence, no clauses joined by commas.
"""
        elif child_age <= 4:
            profile = """
AGE VOCABULARY ENGINE — AGE 3-4:
- Use early-reader, high-frequency words: look, find, help, make, run, jump, play, hold, open, close, happy, sad, brave, kind, big, small, soft, warm, funny, home, garden, toy, bear, rabbit, boat, door, path.
- Introduce only one or two simple storybook words naturally, such as cosy, twinkle, sparkle, whisper, surprise, or adventure.
- Keep new words concrete and easy to understand from the sentence around them.
- Avoid older-child words such as investigate, extraordinary, remarkable, magnificent, responsibility, complicated, mysterious, ancient, impatient, determined, invisible.
- Avoid long noun phrases and poetic descriptions.
- Word budget: about 95% familiar words, 5% new storybook words.
- Sentence rhythm: simple subject-verb-object sentences; short repeated patterns are welcome.
"""
        elif child_age <= 6:
            profile = """
AGE VOCABULARY ENGINE — AGE 5-6:
- Use vocabulary that feels like early independent reading and easy read-aloud comprehension.
- Prefer common concrete words: look, see, find, help, make, take, give, open, close, hold, carry, try, ask, say, go, come, stop, wait, share, fix, friend, door, path, bridge, river, tree, room, garden, castle, dragon.
- Allow only a few gentle story words in the whole story: clue, promise, puzzled, patient, brave, hidden.
- Avoid using richer words on every page. One simple new word is enough.
- Prefer clear concrete verbs over adult or abstract verbs: looked, saw, asked, tried, carried, opened, helped.
- Avoid older vocabulary such as investigate, responsibility, extraordinary, magnificent, peculiar, complicated, astonished, remarkable, consequence, tradition, official, cautious, suspicious, determined, solution, festival, invitation.
- Avoid poetic or abstract phrases like “the village had lost hope”, “the courage inside her heart”, “a symbol of belonging”, “the silence folded around her”, or “hope rose in the room”.
- Avoid figurative language unless a six-year-old can picture it immediately.
- Word budget: about 95% familiar words, 5% gentle new vocabulary.
- Sentence rhythm: short, plain sentences with one clear action.
"""
        elif child_age <= 8:
            profile = """
AGE VOCABULARY ENGINE — AGE 7-8:
- Use confident chapter-book vocabulary while staying read-aloud friendly: discover, puzzled, curious, careful, ancient, narrow, secret, journey, clue, pattern, practice, promise, festival, invention, message, nervous, proud.
- Allow richer descriptive words, but keep each page anchored in clear action.
- New vocabulary may appear more often, but should still be understandable without stopping the story.
- Avoid language that feels like age 11+ fiction: responsibility as a theme, complicated politics, symbolic identity, consequence-heavy explanations, or sophisticated irony.
- Do not flatten the story into age 3-4 language; the child can handle connected clues, clearer motives, and more varied verbs.
- Word budget: about 82-85% familiar words, 15-18% richer story vocabulary.
- Sentence rhythm: allow joined sentences and short clauses, but avoid dense paragraphs.
"""
        elif child_age <= 10:
            profile = """
AGE VOCABULARY ENGINE — AGE 9-10:
- Use richer middle-grade vocabulary: investigate, mysterious, remarkable, determined, responsibility, confidence, invention, challenge, solution, tradition, invisible, complicated, cautious, suspicious, generous, loyal.
- Allow more precise emotional and problem-solving language, but keep the bedtime tone warm and clear.
- The child can handle clues, motives, promises, fairness, pressure, and two connected problems.
- Do not use babyish repetition or over-simple phrasing unless it is dialogue from a younger character.
- Avoid adult literary prose, heavy symbolism, academic wording, or sentences that feel written for teenagers.
- Word budget: about 75-80% familiar words, 20-25% richer vocabulary.
- Sentence rhythm: varied sentence lengths, including some longer sentences with clear clauses.
"""
        else:
            profile = """
AGE VOCABULARY ENGINE — AGE 11-12:
- Use upper-child vocabulary with nuance: extraordinary, uncertainty, consequence, determination, responsibility, independent, reluctant, thoughtful, remarkable, investigate, evidence, contradiction, confidence, loyalty, forgiveness.
- Allow more layered emotions, stronger dialogue, and more precise descriptions while keeping the story bedtime-safe.
- The story should not sound childish, but it should still sound like children's fiction rather than adult literary prose.
- Avoid talking down to the reader with toddler-level repetition, over-explained feelings, or very basic vocabulary throughout.
- Avoid grim, cynical, romantic, violent, or teen-focused themes.
- Word budget: about 65-70% familiar words, 30-35% richer vocabulary.
- Sentence rhythm: varied and fluent, with longer sentences allowed when clear and natural.
"""

        return profile + """
OXFORD-INSPIRED VOCABULARY RULE:
- Match vocabulary, sentence rhythm, dialogue, and abstraction to the child's age band.
- Do not give age-12 vocabulary to a 3, 4, 5, or 6-year-old.
- Do not give babyish 3-year-old language to a 9, 10, 11, or 12-year-old.
- New words are welcome when they help children grow, but they must be age-suitable and clear from context.
- Prefer natural spoken bedtime language over school-workbook language.
- Vocabulary level should change with age even when the story theme stays the same.
"""

    def _age_cognitive_load_block(self, age: Any) -> str:
        """Control how much the child has to remember at once."""
        child_age = self._safe_child_age(age)

        if child_age <= 2:
            profile = """
AGE COGNITIVE LOAD — AGE 0-2:
- Use one location only.
- Use one tiny goal only.
- Use one helper only.
- Do not use clues, mysteries, hidden motives, choices, journeys, or time jumps.
- Repeat the same comforting object, sound, or action so the story is easy to follow.
"""
        elif child_age <= 4:
            profile = """
AGE COGNITIVE LOAD — AGE 3-4:
- Use one location or one very simple transition.
- Use one clear goal and one simple problem.
- Use no more than one magical rule.
- Do not use layered clues, secret maps, puzzles, or several helpers.
- Each page should be understandable even if the child misses the previous detail.
"""
        elif child_age <= 6:
            profile = """
AGE COGNITIVE LOAD — AGE 5-6:
- Use one main goal from Page 1 to Page 7.
- Use one main helper and one main obstacle.
- Use no more than two magical rules, and explain them through action.
- Do not ask the child to remember several names, objects, places, and rules at once.
- Avoid poetic or symbolic openings that sound beautiful but make the story harder to follow.
"""
        elif child_age <= 8:
            profile = """
AGE COGNITIVE LOAD — AGE 7-8:
- Two connected goals are allowed if the link is clear.
- A small mystery may use 2-3 clues.
- Use up to three magical rules, but remind the reader when they matter.
- Keep the main thread visible on every page.
"""
        elif child_age <= 10:
            profile = """
AGE COGNITIVE LOAD — AGE 9-10:
- A subplot or deeper choice is allowed, but it must support the main goal.
- More detailed worlds are allowed, but do not let world-building bury the action.
- Keep named characters, magical rules, and locations controlled.
"""
        else:
            profile = """
AGE COGNITIVE LOAD — AGE 11-12:
- Layered motives, subplots, and more nuanced choices are allowed.
- The main story thread must still remain easy to summarise in one sentence.
- Do not confuse sophistication with overloaded description.
"""

        return profile + """
GENERAL COGNITIVE LOAD RULE:
- If the story starts to feel busy, remove one character, one object, one location, or one magical rule.
- The child and parent should always understand what problem is being solved now.
"""

    def _age_emotional_conflict_block(self, age: Any) -> str:
        """Match emotion, conflict type, and humour to the child's age."""
        child_age = self._safe_child_age(age)

        if child_age <= 2:
            profile = """
AGE EMOTION AND CONFLICT — AGE 0-2:
- Use simple feelings: happy, sleepy, cosy, surprised, sad, or excited.
- Use tiny conflicts: a lost blanket, sleepy animal, missing cuddle, quiet sound, or bedtime routine.
- Humour should be sound-based or visual: a squeak, a wobble, a tiny sneeze, or a silly hat.
"""
        elif child_age <= 4:
            profile = """
AGE EMOTION AND CONFLICT — AGE 3-4:
- Use simple feelings: happy, sad, scared, excited, worried, proud.
- Use simple conflicts: a lost toy, a sleepy animal, a stuck door, a missing hat, or preparing a small party.
- Humour should be obvious and visual, with no wordplay required.
"""
        elif child_age <= 6:
            profile = """
AGE EMOTION AND CONFLICT — AGE 5-6:
- Use child-friendly feelings: worried, shy, proud, disappointed, brave, patient.
- Use clear conflicts: helping a friend, fixing one problem, delivering one invitation, understanding a misunderstanding, or helping someone try again.
- Avoid abstract conflicts such as a kingdom losing hope, a village forgetting courage, or a world needing balance.
- Humour should be easy to picture and should come from behaviour, not complex dialogue.
"""
        elif child_age <= 8:
            profile = """
AGE EMOTION AND CONFLICT — AGE 7-8:
- Use feelings such as confused, jealous, nervous, determined, left out, or responsible.
- Conflicts may include a small mystery, secret, promise, or choice.
- Humour may include simple misunderstandings or character habits.
"""
        elif child_age <= 10:
            profile = """
AGE EMOTION AND CONFLICT — AGE 9-10:
- Use more layered feelings such as guilt, loyalty, pressure, fairness, or responsibility.
- Conflicts may include competing promises, mistakes, trust, teamwork, or a more involved mystery.
- Humour can be drier, but must remain warm and bedtime-safe.
"""
        else:
            profile = """
AGE EMOTION AND CONFLICT — AGE 11-12:
- Use nuanced feelings such as regret, uncertainty, responsibility, forgiveness, independence, or self-doubt.
- Conflicts may involve motives, consequences, identity, loyalty, or difficult choices.
- Keep the tone emotionally mature but still comforting and bedtime-safe.
"""

        return profile + """
ABSTRACT CONCEPT GUARD:
- For children under 7, show feelings through actions instead of explaining abstract ideas.
- Prefer: "nobody wanted to hang the lanterns" over "the village had lost hope".
- Prefer: "the dragon hid behind the chair" over "the dragon doubted himself".
- Do not use symbolic lessons that require adult interpretation.
"""

    def _age_opening_and_page_rules(self, age: Any) -> str:
        child_age = self._safe_child_age(age)
        if child_age <= 2:
            max_named = 1
        elif child_age <= 4:
            max_named = 2
        elif child_age <= 6:
            max_named = 3
        elif child_age <= 8:
            max_named = 4
        else:
            max_named = 5

        return f"""AGE OPENING AND PAGE RULES:
- By the end of Page 1, the reader must clearly know where the child started, what happened, and why the child is involved.
- Page 1 must not introduce more than one main helper, one problem, and one magical setting idea.
- Do not open with a crowded catalogue of poetic details.
- Each page must clearly move the story forward. It may arrive somewhere, reveal something, test an idea, force a choice, create a setback, solve part of the problem, or settle after the result. These are examples, not a fixed sequence.
- Do not introduce a new character, a new place, a new object, and a new problem on the same page.
- Use no more than {max_named} named supporting characters for this age.
- If a page needs explanation to make sense, simplify the page rather than adding more explanation.
"""

    def _age_quality_control_block(self, age: Any) -> str:
        return (
            self._age_cognitive_load_block(age)
            + "\n"
            + self._age_emotional_conflict_block(age)
            + "\n"
            + self._age_opening_and_page_rules(age)
        )

    def _story_clarity_rules(self) -> str:
        return """STORY CLARITY ENGINE:
- Clarity is more important than beautiful writing.
- Prefer clear > clever, simple > poetic, focused > complicated.
- The reader should always know:
  1. Where are we?
  2. Who are we with?
  3. What are we trying to do next?
- Introduce only ONE major new thing per page: one new character, one new place, one new problem, or one new clue.
- Never introduce a new character, a new object, a new place, and a new problem together on the same page.
- Do not introduce several characters, objects, places, and goals in the same paragraph.
- At the start of each page, briefly re-anchor the reader in the current situation.
- Every page should follow clear cause and effect: because A happened, the child did B, which caused C.
- If the story feels busy, remove details rather than add explanations.
- Avoid long chains of events that feel like: this happened, then this happened, then this happened.
- Avoid decorative details that do not help the reader understand the story.
- A tired parent should never have to stop and wonder who a character is, where the story is, or why the child is doing something.
- Before returning the story, silently apply the Lost Test: if a tired parent cannot answer where we are, who we are with, and what we are trying to do next, simplify the page.
"""

    def _character_memory_rules(self) -> str:
        return """PHASE 11 CHARACTER MEMORY AND CALLBACK RULES:
- Treat early details as promises to the reader. If the story introduces a preference, object, phrase, habit, fear, small joke, helper job, or promise, bring at least two of them back later with purpose.
- By Page 2, establish 2-3 reusable memory seeds. Good seeds include: a favourite snack, a repeated phrase, a comfort habit, a helper's job, an unusual object, a small promise, a rule of the place, or a funny misunderstanding.
- Each memory seed must be simple enough for the child's age. Do not create a complicated list of clues for younger children.
- At least one early detail must become useful in the middle of the story, not just decorative.
- At least one early detail must return on the final page as an emotional or visual payoff.
- Characters should remember what other characters said or did. Use this to show friendship, trust, confidence, kindness, patience, or courage through action.
- A side character should not appear, help once, and vanish unless that is the point of the story. If they matter, let their habit, job, phrase, or promise echo later.
- Avoid random callbacks. A callback should either solve a problem, reveal character growth, repair a relationship, create a warm joke, or make the ending feel earned.
- Do not add extra plot just to create callbacks. Reuse what already exists instead.
- The final callback should make a child feel, "I remember that," without the narrator explaining the lesson.
"""

    def _emotional_cohesion_rules(self) -> str:
        return """PHASE 11B EMOTIONAL COHESION RULES:
- Do not merely remember objects. Remember emotions, small conversations, promises, worries, phrases, and choices.
- Select only the 2-4 most meaningful callbacks in the story and make those matter. Do not try to recall every object or detail.
- Give one important supporting character a memorable identity that can be recognised later: a specific job, habit, worry, repeated phrase, unusual tool, or small comic behaviour.
- That supporting character's identity should affect the plot at least once. Avoid generic helpers who only explain the next step.
- Create one simple emotional phrase or idea early in the story, then let the child or helper echo it later through dialogue or action.
- A good emotional callback should sound natural, such as a child remembering a helper's words, repeating a phrase, using a habit, or noticing that someone has changed.
- The child should be the person who makes the decisive emotional or practical choice near the middle or ending. Helpers may guide, but the child should not be carried through the plot.
- Avoid ending by listing everything that happened. The final page should choose one strong emotional callback and one concrete final image.
- Avoid writing "remembered the lesson", "learned that", or "realised". Show memory through what the child says, does, keeps, gives back, or notices.
- If the story includes a repeated phrase, use it no more than twice after the first mention, and make the final use feel earned.
- If a side character changes, show it through behaviour: a worried character pauses, a rushed character waits, a shy character speaks, or a grumpy character helps.
"""

    def _world_logic_rules(self) -> str:
        return """PHASE 11B WORLD LOGIC RULES:
- Give the magical place one simple internal rule, custom, or reason that explains the main problem.
- The rule must be understandable to the child's age and should not require a long explanation.
- Examples: boxes hop when labels are rushed; lanterns only rise after everyone waits for the same breeze; a bakery's biscuits sing only when the oven door is thanked; a post office sorts letters by kindness instead of size.
- Use the world rule to create one obstacle and one solution. Do not add several unrelated magical rules.
- The world should feel handcrafted, not random. Strange details should connect to the setting's jobs, customs, weather, food, animals, or daily routines.
- Prefer one memorable world rule over many magical decorations.
"""

    def _literary_polish_rules(self) -> str:
        return """PILLOWTALES LITERARY POLISH — STRUCTURAL, NOT DECORATIVE:
- Keep the existing clear plot. Do not add complexity merely to sound polished.
- Show important feelings through a visible action, body response, choice, or short line of dialogue.
- Avoid repeatedly naming emotions with lines such as "felt brave", "felt proud", "felt happy", or "was very worried".
- For younger children, use simple concrete behaviour to show feeling, but vary it naturally. Do not default repeatedly to tummy flutters/flip-flops, widened eyes, gasps, smiles, warm feelings in the chest, heart-sinking, wobbling knees, or similar stock reactions.
- Give the story one unforgettable child-friendly moment: a visual mishap, funny misunderstanding, odd habit, or magical detail that affects what happens next.
- Give one important side character a recognisable behaviour that appears at least twice and influences the plot.
- Vary sentence openings. Do not begin several consecutive sentences with the child's name or the same pronoun.
- Let dialogue breathe. A short spoken line may stand alone before the next action.
- Use sensory detail sparingly and concretely: one sound, texture, smell, taste, or movement when it helps the scene.
- Bring back one early detail later as a useful or emotional callback.
- The moral must remain inside the action. Do not explain it.
- The last page must not introduce a new named friend, helper, creature, location, object, or secret.
- End on a concrete image, action, sound, or callback from this story rather than a summary of how the child felt.
- A strong final story sentence lets the listener picture or hear something already established: a wave, chirp, ribbon, crown, lantern, blanket, laugh, pawprint, feather, star, or other story-specific detail.
- Do not end the story with generic achievement wording such as "felt like the bravest...", "was very proud", "was ready for anything", or "had learned an important lesson".
"""

    def _ending_engine_rules(self) -> str:
        return """PHASE 12 ENDING ENGINE — NON-NEGOTIABLE:
- You are not starting a new scene. You are finishing the exact story already written.
- Everything on the final page must follow directly from the existing goal, problem, characters, setting, promises, jokes, and objects.
- Do not change direction or replace the story with a generic bedtime ending.
- Resolve the main external problem using actions, choices, relationships, clues, or rules already established.
- Then show the emotional payoff through what the child or supporting character says or does.
- Reuse one meaningful earlier detail: a promise, object, phrase, joke, comfort habit, helper behaviour, relationship moment, or world rule.
- The callback must feel earned. It should solve, comfort, repair, reward, or quietly show change.
- Let the characters briefly enjoy the result. This afterglow should be part of this story, not a generic celebration.
- Bring the child to a clearly safe and settled place already established or naturally connected to the story.
- After the resolution, slow the pace with simple actions and fewer details.
- Use one fitting bedtime image only when it belongs naturally in this story.
- Do not explain the moral. Never write that the child learned, realised, understood, or remembered the lesson.
- A bedtime story does not end when the problem stops. It ends when the child has landed: RESOLVE the central story question, REFLECT by showing the consequence/change, then SETTLE with a brief safe low-energy afterglow.
- The decisive resolution must be underway by Page 6. Do not spend Page 7 discovering the entire solution and leave no room for consequence and settling.
- Do not state, paraphrase, define, interpret, summarise, or explain the selected moral in dialogue, narration, internal thought, reflection, or the final sentences. The reader should infer it from choices and consequences.
- Elegant moral commentary still counts as explanation. Do not say that a virtue was the secret, key, answer, magic, or thing that made the solution work after the action has already shown it.
- The settling phase must use concrete story-specific aftermath, sensory detail, action, sound, or callback rather than interpreting what the protagonist learned.
- Do not engineer an obviously instructional final-page event solely to demonstrate the moral. The ending must grow from story material already established.
- CLOSE WHAT YOU OPEN: before settling, give an outcome to every meaningful thread the story deliberately raised — an ownership question, promise, missing person/object, explicit question, relationship need, or wider stake. Harmless speculative colour does not need an answer, but a setup presented as important must not simply disappear.
- Do not introduce a new character, location, task, conflict, clue, magical object, mystery, or promise.
- Never finish with another adventure waiting, a door opening, a clue appearing, a sound in the distance, a character promising to return, or any invitation to continue.
- The final story sentence must be specific to this story, easy to read aloud, emotionally complete, and impossible to mistake for a mid-story sentence.
- End on a concrete image, action, sound, or callback involving something already established in the story.
- Do not end on a summary of the child's emotion or achievement.
- Never use a final sentence such as "felt like the bravest...", "was very proud", "was ready for anything", or another generic self-description.
- After that final story sentence, write exactly: The End.

FINAL ENDING CHECKLIST — SILENTLY VERIFY ALL:
- the original main problem is resolved
- the resolution grows from earlier events
- emotional reward is shown
- one earlier detail returns naturally
- no new plot thread appears
- the child and important characters are safe and settled
- the pace slows after the resolution
- the last story sentence is a concrete image, action, sound, or callback from this specific story
- the last story sentence is not a generic feeling or achievement statement
- no moral explanation
- no sequel hook
- no unanswered question
- the page ends exactly with The End.
"""

    def _story_spine_block(
        self,
        request: GenerateStoryRequest,
        title: Optional[str] = None,
        first_page: Optional[str] = None,
    ) -> str:
        title_line = title or "the story title created with Page 1"
        opening_text = (first_page or "").strip()
        opening_excerpt = opening_text[:1200] if opening_text else (
            "Page 1 must establish one clear wish, problem, question, promise, or emotional need."
        )

        if self._is_folk_adventure_request(request):
            seed = self._select_living_world_episode_seed(request) or {}
            return f"""FIXED LIVING WORLD EPISODE SPINE — DO NOT DRIFT:
- Story title: {title_line}
- Selected episode seed: {json.dumps(seed, ensure_ascii=False)}
- Page 1 establishes the permanent episode promise:
  {opening_excerpt}
- Keep the same protagonist and central world-specific problem from page to page.
- Every major event must deepen, complicate or resolve that problem.
- The listening child never appears in the episode.
- Do not replace the premise with an object-retrieval, memory, wish, shell, ribbon, portal or moral demonstration plot.
- By Page 4, the story must have materially changed direction or understanding through a meaningful clue, reveal, decision or reversal.
- Page 5 must contain the strongest genuine setback, failed attempt, difficult choice or complication. Do not let the protagonist walk directly from discovery to easy success.
- Page 6 delivers the decisive action and climax. The protagonist must drive it.
- Page 7 may complete the already-established climax when needed, but it must also provide consequence, emotional payoff, an earned callback and a safe settled close.
- Never save the basic cause, culprit or entire solution for an unexplained last-page invention.
"""

        if self._v8_applies(request):
            moral_v8 = f"- Private moral: {request.moral} (shown through the child's choices, never stated).\n" if self._moral_requested(request) else ""
            big_idea = str((_quality.get_state(request).get("v8_outline") or {}).get("big_idea") or "").strip()
            return f"""STORY SPINE:
{moral_v8}- Page 1 is the fixed opening promise:
  {opening_excerpt}
- Keep Page 1's one central want alive on every page; every event moves toward it. Do not swap it for a different,
  more convenient plot.
""" + (f"- The big idea (keep it at the centre of every page): {big_idea}\n" if big_idea else "") + _quality.plan_spine_block(_quality.get_state(request).get("plan"))

        moral_lines = (
            f"""- Requested moral: {request.moral}
- The requested moral must remain recognisable through the child's choices and consequences, but must never be lectured or repeatedly named.
- At least one meaningful choice in the middle and the decisive action near the ending must demonstrate the moral."""
            if self._moral_requested(request)
            else "- No moral was requested. Do not invent, demonstrate or validate one."
        )

        return f"""FIXED STORY SPINE — DO NOT DRIFT:
- Story title: {title_line}
- Theme: {request.customTheme or request.theme}
{moral_lines}
- Page 1 is the permanent opening promise of this story:
  {opening_excerpt}
- Identify the ONE central wish, problem, question, promise, or emotional need established there and keep it active from page to page.
- Every major event must deepen that same problem, reveal something important about it, test the child's choices, or move directly toward its resolution.
- Do not replace the opening promise with a more convenient object-retrieval, repair, delivery, celebration, or generic magical-task plot unless Page 1 clearly established that plot.
- Preserve one simple Page 1 detail as an ending callback: an object, phrase, wish, sound, promise, joke, helper behaviour, or image.
- The child must make at least one meaningful choice that changes what happens next.
- Page 6 must bring the original problem to its decisive resolution or make that resolution inevitable.
- Page 7 must answer or fulfil the opening promise, complete the emotional change, reuse the callback naturally, and settle safely.
- The ending is incomplete if it only fixes an object or completes a task while leaving the opening wish, question, relationship, or emotional need unanswered.
- The ending should depend on specific events, choices, relationships, clues, habits, or rules from this story. If it could be pasted into another story with only the names changed, it is not good enough.
""" + _quality.plan_spine_block(_quality.get_state(request).get("plan"))

    def _record_rule_fingerprints(self, request: GenerateStoryRequest) -> None:
        """Fix 5: record exactly which rule-text versions this story used."""
        try:
            trace = _quality.get_trace(request)
            if trace.get("rules"):
                return
            rules = {
                "author_voice": self._children_author_voice_rules(),
                "first_page_spine_setup": self._first_page_spine_setup_rules(request),
                "name_pronoun": self._natural_name_pronoun_rules(),
                "first_page_quality": self._standard_bedtime_first_page_quality_rules(request),
                "read_aloud_cadence": self._natural_read_aloud_cadence_rules(),
                "elite_quality": self._standard_bedtime_elite_quality_rules(request),
                "narrative_progression": self._bedtime_narrative_progression_rules(),
                "ending_engine": self._ending_engine_rules(),
                "age_lock": self._first_page_age_prompt_rules(request.age),
                "oxford_profile": self._oxford_inspired_age_profile_block(request.age),
                "oxford_vocabulary": self._age_vocabulary_block(request.age),
            }
            trace["rules"] = {key: _quality.fingerprint(value) for key, value in rules.items()}
            trace["rules_combined"] = _quality.fingerprint("|".join(trace["rules"].values()))
        except Exception as exc:
            _quality.trace_set(request, "rules_error", str(exc)[:200])

    def _first_page_spine_setup_rules(self, request: GenerateStoryRequest) -> str:
        moral_line = (
            f"- Connect it naturally to the requested moral: {request.moral}."
            if self._moral_requested(request) else
            "- No moral is requested. Do not invent a moral requirement."
        )
        return f"""STORY SPINE SETUP:
- Establish exactly one clear opening promise, problem, opportunity or conflict.
- Make it strong enough to guide all seven pages.
{moral_line}
- Plant one simple detail that can return meaningfully in the ending.
- Do not solve it on Page 1.
- Do not create several unrelated mysteries, objects, destinations or goals.
"""

    def _narrative_progression_repetition_rules(self) -> str:
        """Shared progression guard for Bedtime Stories and Story Worlds.

        Prompt-only. It prevents semantic repetition and mid-story stalling
        without changing page counts, Canon facts, narration, polling, storage,
        subscriptions, Parent Voice, or Page-1-first playback.
        """
        return """NARRATIVE PROGRESSION & REPETITION — GLOBAL:
- Every paragraph must earn its place by adding at least one new action, consequence, discovery, decision, dialogue beat, relationship change, useful reaction, or piece of story information.
- Do not restate an event, feeling, intention, problem, discovery, consequence, description, or explanation the reader already understands merely to add emphasis, atmosphere, length, or a transition.
- SHOW ONCE, THEN ADVANCE: when an action, gesture, sensory detail, consequence, or line of dialogue already makes a fact, feeling, intention, or problem clear, do not follow it with narrator commentary that translates the same beat for the reader. Let the next sentence add a new action, consequence, question, or discovery instead.
- Do not recap the previous page at the start of the next page. Re-anchor only when clarity genuinely requires it, and then use the fewest words needed before advancing.
- Do not describe one developing action across several paragraphs by repeating the same change in slightly different words. Once the result of an action is clear, move to its next consequence.
- Do not let the middle or late story stall by summarising progress already made. A setback must create a genuinely new obstacle, consequence, choice, or understanding.
- Dialogue must add something: a decision, disagreement, clue, misunderstanding, emotional shift, plan, consequence, or character revelation. Do not use dialogue to repeat narration.
- A callback is not repetition when it returns with a new purpose: it solves something, changes a choice, deepens a relationship, pays off a joke, or completes an emotional thread.
- Deliberate repetition is allowed for age-appropriate rhythm, humour, suspense, a refrain, or very young-child comprehension, but each repeated beat must have a clear storytelling purpose and must not replace forward movement.
- For Canon, preserve distinct protected events even when they resemble one another. Never merge, omit, or rewrite separate canonical events just to avoid repetition; instead tell each once, clearly, then move on.
- Each page must advance the story to a new narrative state. Once a fact, emotion, motivation, obstacle, discovery, intention, or consequence has been clearly established, do not keep elaborating on that same state with additional descriptions, observations, dialogue, or near-duplicate wording. Move to the next meaningful beat.
- Before writing each page, silently identify what must be meaningfully different by the end of that page. The page should begin from one story state and end in a changed one: a new action taken, consequence created, discovery made, decision reached, relationship shifted, obstacle changed, or understanding gained. Description and dialogue may enrich that movement, but must not delay it.
- Before finishing each page, silently ask: "What changed on this page?" If the answer is only that an already-known fact, feeling, problem, intention, or discovery was described again, revise the page so the story advances to a genuinely new state.
"""

    def _bedtime_narrative_progression_rules(self) -> str:
        """Bedtime-only hard progression contract.

        Prompt-only. This is the authoritative momentum rule for standard
        Bedtime Stories. It does not change Story Worlds/Canon generation or
        any runtime narration, polling, storage, page-count, or playback behaviour.
        """
        return """BEDTIME STORY FORWARD PROGRESSION — HARD REQUIREMENT:
- RULE PRIORITY: for standard Bedtime Stories, these progression rules override creative embellishment. Humour, callbacks, atmosphere, character quirks, dialogue, description, and moral signalling must never delay required forward movement or cause a completed story beat to be retold.
- Every non-settling story beat MUST change the story state by adding at least one genuinely new action, consequence, discovery, decision, obstacle, relationship change, or necessary understanding. More words about an unchanged state are NOT progression.
- Build causally: PREVIOUS RESULT -> NEXT ACTION -> NEW CONSEQUENCE -> CHANGED SITUATION. The changed situation must give the protagonist, helper, or story world something meaningfully new to respond to.
- SHOW ONCE -> ADVANCE. Once action, dialogue, expression, sensory detail, or consequence makes a fact, feeling, intention, failure, discovery, or problem clear, that information is COMPLETE. Do not restate, paraphrase, interpret, translate, summarise, or emotionally explain it. Move to the next meaningful beat.
- REALISE ONCE -> ACT. The protagonist may have at most ONE short realisation or decision beat about the same issue before taking consequential action. Never express the same understanding through internal thought, narration, and dialogue. Choose the strongest form once, then act.
- RESULT -> CONSEQUENCE. When an attempt succeeds or fails, carry that result forward permanently. Do not reset to the previous state, repeat the attempt in different wording, or spend another beat confirming a result the reader has already seen.
- NO SEMANTIC DUPLICATION. Different wording does not make information new. If two sentences or paragraphs substantially communicate the same fact, feeling, intention, problem, discovery, interpretation, or consequence, keep the stronger one and use the remaining space to advance the story.
- DIALOGUE MUST CHANGE SOMETHING. Dialogue must cause or reveal a decision, disagreement, clue, misunderstanding, plan, consequence, relationship shift, or genuinely new information. It must not repeat narration or merely confirm what is already obvious.
- ONE SIMPLE OBSTACLE MUST NOT CONSUME MULTIPLE PAGES. Once the initial problem, choice, or obstacle is understood, the next page must attempt, transform, complicate, or resolve it; it may not merely reconsider or re-describe it. By Page 4, the story must have materially advanced beyond the initial setup so the main adventure has room to unfold before the Page 6 resolution and Page 7 settling.
- MORAL = CAUSAL STRUCTURE, NEVER COMMENTARY. A requested moral may shape choices and consequences, but once those actions make it inferable, move on. Never explain why an action demonstrates the moral or restate its meaning afterward. One insight is enough.
- PAGE-STATE TEST: before completing each non-final page, silently compare its beginning and ending. At least one meaningful story state MUST have changed. If the only difference is extra description, reaction, explanation, reconsideration, or restatement of something already known, the page FAILS this requirement and MUST be rewritten before output.
- Preserve age-appropriate causal clarity. Younger children may receive explicit explanation only when a cause, consequence, motive, or transition has NOT already been made clear. Simplicity is allowed; redundant explanation is not.
- PURPOSEFUL REPETITION ONLY. Later callbacks, recurring motifs, refrains, humour, suspense, soothing rhythm, and very-young-child repetition are allowed when the return adds new narrative, emotional, comic, sensory, or settling value. A callback with a new purpose is cohesion; repetition without a new purpose is not.
- FINAL-PAGE EXCEPTION: bedtime settling does not need to advance the plot, but it is NOT exempt from semantic duplication. Quiet sensory detail, restored surroundings, relaxation, and earned callbacks may slow the pace only when each sentence adds new settling or emotional value rather than explaining what the protagonist learned.
- Across all seven pages, the protagonist's choices and consequences must form a visible chain of progress toward the ending, not a collection of loosely related moments or repeated reconsiderations of the same problem.
"""

    def _natural_read_aloud_cadence_rules(self) -> str:
        """Shared prose-rhythm guidance for Bedtime Stories and Story Worlds.

        Prompt-only. This improves spoken cadence without changing page counts,
        Canon facts, completion gates, narration, polling, storage, subscriptions,
        Parent Voice, or Page-1-first playback.
        """
        return """NATURAL READ-ALOUD CADENCE — GLOBAL:
- Write for the ear as well as the eye. Each page should sound natural when spoken aloud at a calm storytelling pace.
- Follow the selected age/audience sentence-complexity rules, but vary sentence length and structure naturally within that level. Do not make every sentence the same size or shape.
- Mix short action or dialogue sentences with occasional longer flowing sentences when the listener's age/audience can comfortably follow them. Younger-child prose should remain simple even while its rhythm varies.
- Avoid several consecutive sentences built from the same grammatical pattern, the same subject opening, or repeated "X did... X did... X did..." construction.
- Let dialogue break up narration naturally. Keep spoken lines and attributions easy to hear and understand; do not force dialogue merely to create variety.
- Use punctuation as natural breathing guidance. Avoid breathless chains of clauses, overlong sentences, and a machine-like sequence of equally clipped sentences unless very-young-child rhythm deliberately requires it.
- Paragraphs should represent natural story beats. When a page requires two paragraphs, they do not need to be equal in length; divide them where the action, focus, speaker, or emotional beat naturally shifts.
- Do not create artificial rhythm through repeated adjectives, adverbs, character labels, sentence openings, or filler transitions.
- Preserve deliberate refrains, folklore formulas, comic repetition, suspense beats, and age-appropriate patterned language when they have a real storytelling purpose.
- Before returning a page, silently read its rhythm as spoken prose. If it sounds mechanical, monotonous, rushed, or awkward to breathe through, rewrite for smoother cadence without adding filler or changing the story's events.
"""

    def _story_flow_rules(self) -> str:
        """Surgical anti-repetition guidance with persistent moral visibility."""
        return """STORY FLOW AND MORAL RESTRAINT:
- Keep the opening promise active from Page 1 to Page 7. Treat any requested moral as a hidden design constraint rather than words the story needs to say.
- The requested moral must remain recognisable through the protagonist's choices, consequences, relationships, and final resolution.
- Do not name, paraphrase, define, interpret, summarise, or explain the moral in dialogue, narration, internal thought, reflection, or the final lines.
- Use a clean reasoning progression when the protagonist must work something out: TRY -> NOTICE -> ADJUST -> ACT. Do not spend several paragraphs or adjacent pages circling the same insight before acting.
- Allow at most one short realisation or decision beat before the action that demonstrates it. If the reader can infer the idea from behaviour and consequence, delete the explanatory sentence.
- At least one meaningful choice in the middle and the decisive action near the ending must clearly demonstrate the moral.
- Characters should not stop to explain what the reader has just seen. The narrator must not do so either: avoid an immediate explanatory echo after a clear action, expression, sound, or line of dialogue.
- Do not state the same discovery, interpretation, feeling, or moral twice in slightly different wording. Once the reader can infer it from action or dialogue, move the story forward.
- Show the moral through choices, dialogue, consequences, changed behaviour, and the final resolution.
- Conspicuous setup must pay off: if a detail is presented as unusual, important, magical, mysterious, promised, or memorable, make it useful later or do not emphasise it.
- Trust children to understand an obvious moral from what happens, but do not allow the moral to disappear from the plot.
- Do not make every encounter follow the same sequence of event, moral reminder, reward, and reset.
- If the same scene pattern has appeared twice, the next page MUST use a different kind of event: dialogue, discovery, setback, surprise, cooperation, a difficult choice, or a quiet emotional turn.
- Never write three consecutive pages built around the same encounter shape, such as meeting a new character, hearing a similar problem, and moving on.
- The central conflict must appear no later than Page 3.
- Pages 4 and 5 must deepen that same conflict rather than replacing it with a different problem.
- Repeated phrases, counts, glowing objects, rewards, or symbolic reactions may return only when they move the plot or create a meaningful callback.
- A child should remember the adventure first and understand the moral through it, without the narrator explaining it word by word.
"""

    def _bedtime_story_flow_essentials(self) -> str:
        """Unique standard-Bedtime flow protections without duplicate progression rules."""
        return """BEDTIME STORY FLOW — ESSENTIALS ONLY:
- Keep the opening promise from Page 1 active through the ending; do not replace it with a different central problem.
- Conspicuous setup must pay off: if a detail is presented as unusual, important, magical, mysterious, promised, or memorable, make it useful later or do not emphasise it.
- If the same scene pattern has appeared twice, the next page must use a different kind of event rather than repeating that pattern a third time.
- The central conflict must be visible no later than Page 3. Pages 4 and 5 must deepen that same conflict rather than replacing it.
"""

    def _bedtime_prose_polish_essentials(self) -> str:
        """Small prose-only polish layer for standard Bedtime continuation pages."""
        return """BEDTIME PROSE POLISH — ESSENTIALS ONLY:
- Show important feelings through a visible action, choice, body response, or short line of dialogue rather than repeatedly naming the emotion.
- Avoid stock reactions and vary sentence openings naturally.
- Use sensory detail sparingly and concretely when it helps the scene.
- Let dialogue breathe, but use it only when it adds story value.
"""

    def _page_narrative_role(self, page_number: int) -> str:
        """Return the single structural job for the next continuation page.

        This is prompt-only and keeps the existing Page-1-first architecture,
        one-page background batches, storage flow, narration, and timing intact.
        """
        roles = {
            2: """PAGE 2 ROLE — DEEPEN THE PROMISE:
- Deepen the exact wish, problem, question, promise, or emotional need from Page 1.
- Introduce only one useful helper, clue, obstacle, or world rule.
- End with a clear complication, decision, or next step.
- Do not begin a repeated tour of characters or places.
""",
            3: """PAGE 3 ROLE — FIRST REAL COMPLICATION:
- Let the first attempt partly fail, create a new difficulty, or reveal that the problem is not as simple as it looked.
- The complication must grow from Pages 1-2, not from a new subplot.
- Do not repeat Page 2's scene shape.
- The child must notice, ask, choose, or try something that affects what happens next.
""",
            4: """PAGE 4 ROLE — MIDPOINT TURN:
- Change the direction or understanding of the story.
- Reveal one unexpected, funny, magical, or emotional truth that makes the child rethink the plan.
- The child must make a meaningful decision here that changes what happens next.
- If a moral was requested, begin earning it through this decision or its consequence; do not merely mention the moral.
- Bring forward an established clue, relationship, rule, promise, habit, or themed element rather than inventing a convenient solution.
- Do not add another similar helper encounter, collection stop, or repeated version of the same problem.
""",
            5: """PAGE 5 ROLE — STRONGEST SETBACK:
- Create the greatest obstacle, setback, or difficult choice in the story.
- The setback must be a NEW consequence, obstacle, choice, or discovery. Do not recap earlier attempts, restate the central problem, or replay an earlier scene in different wording.
- Success should briefly feel uncertain, but never frightening.
- Do not solve the main problem on this page.
- The child should pause, test an idea, or wonder what to do next before becoming ready to act.
- Bring back one earlier clue, promise, habit, object, joke, relationship, themed element, or world rule and make it matter.
- If a moral was requested, the protagonist's response to this setback must set up the moral-in-action choice that will drive Page 6. Do not leave the moral for the ending to explain or repair.
- Everything introduced here must already belong to the existing story.
- Do not introduce another quest, helper, mystery, location, or magical rule.
- End with the child ready to take the decisive action on Page 6.
""",
            6: """PAGE 6 ROLE — DECISIVE ACTION AND CLIMAX:
- The child must take the decisive action. Helpers may contribute, but they must not solve it for the child.
- The decisive solution must come from something the protagonist notices, remembers, chooses, tries, creates, or connects from earlier in the story. Do not let the final route, answer, or solution simply appear conveniently.
- If a moral was requested, the decisive action itself must demonstrate it through a real choice and consequence. Do not rely on another character performing the moral at the end.
- If no moral was requested, resolve the problem through the protagonist's established choices, skills, relationships, clues, or story rules without inventing a lesson.
- Resolve the main external problem here, or make the final consequence inevitable using only established material.
- Include the story's most memorable moment: magical, funny, surprising, or emotional.
- This page must feel like the peak of the adventure, not merely preparation or another attempt.
- Leave Page 7 only for the completed result, emotional payoff, callback, and calm settling.
""",
            7: """PAGE 7 ROLE — PAYOFF AND BEDTIME LANDING:
- Begin after the decisive action, with the main problem already resolved or visibly completing.
- Show the emotional and relationship payoff through action or dialogue.
- Make the payoff visibly result from the protagonist's earlier decisive action or earned choice, rather than simply happening around them.
- Reuse one earned callback from Pages 1-6.
- Close any meaningful thread deliberately opened earlier: ownership, promise, missing person/object, explicit question, relationship need, or wider stake. Do not leave an important Page 1-6 setup hanging merely because the local obstacle is solved.
- Let the characters briefly enjoy the result, then slow the pace and settle safely.
- Do not add a new surprise, task, character, object, place, or problem.
""",
        }
        return roles.get(page_number, "")

    def _very_young_bedtime_page_role(self, age: Any, page_number: int) -> str:
        """Simplified standard-Bedtime progression for ages 0, 1 and 2 only.

        Keeps the seven-page architecture while removing older-child midpoint,
        setback, clue and climax requirements that conflict with toddler
        comprehension. Ages 3+ keep the existing page-role engine unchanged.
        """
        child_age = self._safe_child_age(age)
        if child_age >= 3:
            return self._page_narrative_role(page_number)

        if child_age == 0:
            roles = {
                2: "AGE 0 PAGE 2: Repeat the familiar sound, object or action from Page 1 with one tiny variation.",
                3: "AGE 0 PAGE 3: Add one familiar animal, sound or movement. Keep the same place.",
                4: "AGE 0 PAGE 4: Repeat the favourite sound or action. No problem or decision.",
                5: "AGE 0 PAGE 5: Move gently toward comfort: cuddle, blanket, quiet animal, soft light or familiar bedtime action.",
                6: "AGE 0 PAGE 6: Slow the rhythm. Repeat one comforting word, sound or action already used.",
                7: "AGE 0 PAGE 7: Calm bedtime landing. One familiar callback, one safe image, and a simple night-night ending.",
            }
        elif child_age == 1:
            roles = {
                2: "AGE 1 PAGE 2: Repeat the Page 1 action with one simple animal, sound or movement.",
                3: "AGE 1 PAGE 3: Let Emily and the helper do one tiny action together. Keep cause and effect immediate.",
                4: "AGE 1 PAGE 4: Add one tiny obstacle such as something being out of reach, sleepy, stuck or missing nearby. No reasoning chain.",
                5: "AGE 1 PAGE 5: Try one obvious action. Use repetition or a sound the child can anticipate.",
                6: "AGE 1 PAGE 6: Solve the tiny problem directly through one concrete action.",
                7: "AGE 1 PAGE 7: Share, cuddle, wave, rest or go home. Repeat one earlier sound/action and settle for sleep.",
            }
        else:
            roles = {
                2: "AGE 2 PAGE 2: Deepen the one simple goal with one helper or repeated action.",
                3: "AGE 2 PAGE 3: Show one obvious small problem. Keep one place and one main goal.",
                4: "AGE 2 PAGE 4: Try one simple idea. If it does not work, show that immediately and gently.",
                5: "AGE 2 PAGE 5: Try one second simple action using something already introduced.",
                6: "AGE 2 PAGE 6: Solve the tiny problem clearly and concretely.",
                7: "AGE 2 PAGE 7: Enjoy the result, repeat one earlier detail, and settle into a calm ending.",
            }
        return roles.get(page_number, "")

    def _very_young_bedtime_override(self, age: Any) -> str:
        """Late prompt override for standard Bedtime ages 0-2.

        It intentionally wins over generic older-child storycraft requirements
        without touching Story Worlds, Canon, Folk Adventures or reader timing.
        """
        child_age = self._safe_child_age(age)
        if child_age == 0:
            return """AGE 0 OVERRIDE — HIGHEST PRIORITY FOR THIS PAGE:
- This is a baby listening experience, not a conventional adventure.
- Use real familiar words plus rhythm/sounds; never sounds alone.
- Tiny phrases only. One place. One comforting action.
- No clue, mystery, plan, helper chain, setback, decision, climax, abstract moral or problem-solving.
- Repetition is desirable when soothing and easy to anticipate.
- Prefer name + action + sound: "Emily taps. Tap, tap." """
        if child_age == 1:
            return """AGE 1 OVERRIDE — HIGHEST PRIORITY FOR THIS PAGE:
- Use only very simple words and visible actions a one-year-old can hear and picture.
- One place, one tiny action, at most one helper/animal at a time.
- No multi-step reasoning, inferred motives, pretend explanations, clue chains, plans, choices, complex magic or abstract moral.
- Repetition, animal sounds and movement sounds are desirable.
- If a sentence contains more than one idea, split it or simplify it."""
        if child_age == 2:
            return """AGE 2 OVERRIDE — HIGHEST PRIORITY FOR THIS PAGE:
- Tell one very simple picture-book story.
- One main goal, one helper, one tiny obstacle and obvious cause/effect.
- Use short concrete sentences, repetition, simple dialogue and visible actions.
- No layered mystery, several clues, complex choice, subplot, abstract lesson or multi-step strategy."""
        return ""

    def _page_tension_rules(self, page_number: int) -> str:
        """Control narrative escalation without changing the selected plot."""
        rules = {
            2: """PAGE 2 TENSION:
- The situation should feel slightly more difficult or more important than Page 1.
- Introduce or sharpen the central conflict if Page 1 only hinted at it.
- Do not solve anything yet.
""",
            3: """PAGE 3 TENSION:
- The child's first approach should only partly work, fail safely, or reveal a larger difficulty.
- The central conflict must now be unmistakably clear.
- Raise the stakes through consequences already connected to the opening promise.
""",
            4: """PAGE 4 TENSION:
- Change the direction or understanding of the story.
- Reveal something unexpected that forces the child to reconsider the plan.
- The child must make an important decision that affects the remaining pages.
""",
            5: """PAGE 5 TENSION:
- This is the emotional low point and strongest setback.
- Success should briefly feel uncertain, but never frightening.
- Do not solve the main problem here.
- Do not introduce a new idea merely to create tension.
""",
            6: """PAGE 6 TENSION:
- Bring every important story thread toward the decisive action.
- The child should succeed because of choices, relationships, clues, habits, or learning established earlier.
- This is the peak; do not postpone the solution to Page 7.
""",
            7: """PAGE 7 TENSION:
- Add no new tension.
- Let the story release its energy and settle.
- Focus on payoff, callback, safety, and calm completion.
""",
        }
        return rules.get(page_number, "")

    def _natural_name_pronoun_rules(self, protect_canon_names: bool = False) -> str:
        """Global natural name/pronoun guidance for all story-generation paths.

        Prompt-only: this changes prose guidance, not stored names, Canon facts,
        narration, pronunciation, page flow, polling, or post-processing.
        """
        canon_rules = ""
        if protect_canon_names:
            canon_rules = """
CANON NAME PROTECTION:
- Pronouns may replace unnecessary repetition, but they never change Canon identity.
- Whenever a protected Canon name is actually written, preserve its stored spelling, accents, spacing and capitalisation exactly.
- Do not invent nicknames, anglicise, de-accent, respell, modernise or arbitrarily shorten protected names.
- A shortened Canon form is allowed only when the existing Canon rules explicitly permit that exact form.
"""

        return """NATURAL NAME & PRONOUN USAGE — GLOBAL STORYTELLING RULE:
- Introduce the protagonist clearly by name.
- Once the protagonist's identity is established, avoid unnecessarily repeating the name in consecutive or closely spaced sentences.
- When it is obvious who is acting, prefer the natural pronoun for that character rather than repeating the name.
- Reintroduce the protagonist's name when needed for clarity, after another character becomes the focus, following a scene or viewpoint transition, when pronouns could be ambiguous, or when the name adds genuine emotional or narrative emphasis.
- Keep personalisation present where the story mode allows it, but make it sound like natural human storytelling rather than repeated name insertion.
- Do not use a numeric name-frequency limit. Choose names or pronouns according to clarity, rhythm and natural prose.
- Do not mechanically replace names in post-processing; write the sentence naturally in the first place.
- Avoid several consecutive sentences beginning with the same name or the same pronoun when natural sentence variation is possible.
""" + canon_rules

    def _children_author_voice_rules(self) -> str:
        """Positive author-quality guidance for standard personalised stories.

        Prompt-only. This does not imitate any named writer and does not touch
        Story Worlds, narration, chunking, polling, reader state or storage.
        """
        return """CHILDREN'S AUTHOR VOICE — 9.8 QUALITY TARGET:
- Write with the warmth, confidence, wit, rhythm and specificity of an experienced children's author, while remaining completely original. Do not imitate or mention any named author.
- The prose must feel deliberately written for this particular story, not assembled from familiar children's-story phrases.
- Give the protagonist and important side characters personality through what they say, notice, misunderstand, avoid, attempt and choose. Let them occasionally hesitate, guess wrongly, change their mind or make a small harmless mistake.
- Prefer concrete, story-specific observations over generic fantasy decoration. One unusual detail that belongs to this adventure is better than several interchangeable glowing, sparkling or magical descriptions.
- Vary sentence rhythm naturally. Mix short punchy lines, dialogue, and longer clear sentences appropriate to the child's reading age. Do not make every paragraph follow the same sentence pattern.
- Dialogue should sound spoken. Characters may interrupt, disagree gently, joke, misread a situation, or answer imperfectly. Avoid dialogue whose only purpose is to explain the plot to the reader.
- Trust the reader. If an action, pause, expression, consequence or line of dialogue already communicates the feeling or lesson, do not explain it again.
- Distinguish redundant explanation from intentional story continuity. Do not restate the meaning of an earlier event merely to remind the reader, but preserve purposeful callbacks, recurring details, planted clues, promises, objects, places, phrases and consequences when they return to develop the story or deliver a later payoff. A repeated detail is valuable when its return does new narrative work; repetition is unwanted when it only explains again what the reader already understands.
- Let quiet moments count. Not every page needs a magical reveal, glowing object, new helper or spectacle. A choice, conversation, failed idea, observation or small act can carry a scene.
- Hide the story framework. The reader must never feel an obvious template of setup, clue, helper, setback, climax and moral, even though the story remains structurally complete.
- Include at least one memorable line, comic beat, behaviour, image or callback that could only belong to this story and that a child might repeat the next day.
- Avoid formulaic generated-story commentary such as 'This was definitely...', 'This was going to be...', 'With a determined breath...', 'her eyes twinkled', 'a little flutter of excitement', 'she realised that...', or close equivalents unless the wording is genuinely necessary and fresh.
- Never announce the child's numerical age in the story prose. Age is an internal writing calibration only.
"""

    def _standard_bedtime_first_page_quality_rules(self, request: GenerateStoryRequest) -> str:
        """Compact quality guard for the speed-critical standard Page 1 call."""
        moral_line = (
            f"- Internal moral target: {request.moral}. This label is PRIVATE PLANNING METADATA, not story vocabulary. Do not use the selected moral label in the title or Page 1 prose. Set up a concrete desire, obstacle or temptation so the protagonist can demonstrate the idea later through action and consequence; do not announce, define, teach or foreshadow the lesson."
            if self._moral_requested(request)
            else "- No moral was requested. Do not invent one."
        )
        return f"""PAGE 1 QUALITY GUARD:
- The child's age is internal calibration only. Never state or hint at the numerical age in the story prose.
- Treat the selected theme as a promise: introduce its central subject or a direct path to it now.
- Establish one clear want, problem, question, opportunity or tension that can carry the story.
- Plant one useful, story-specific detail that can pay off later; avoid conspicuous details with no purpose.
- Keep the protagonist active. They should notice, decide, attempt, question or choose rather than simply being led from clue to clue.
- Give Page 1 a natural human hook, not a generic magical-object reveal by default.
{moral_line}
- Use natural names/pronouns, plain prose only, and no Markdown or formatting symbols.
- Avoid stock AI reactions, explanatory emotion, decorative simile overload and formulaic phrases such as 'This was going to be...' or 'With a determined breath...'.
"""

    def _standard_bedtime_elite_quality_rules(self, request: GenerateStoryRequest) -> str:
        """Focused quality rules for standard personalised Bedtime Stories only.

        Prompt-only. This deliberately does not touch Story Worlds, narration,
        chunking, polling, page ownership, reader state, storage or subscriptions.
        """
        moral_rule = (
            f"- Requested moral: {request.moral}. Treat it as PRIVATE HIDDEN DESIGN METADATA, not story vocabulary. NEVER use the selected moral label itself in the title or story prose. Build the idea into a concrete desire/temptation, one meaningful choice, and its natural consequence before the final page. Do not name, paraphrase, define, interpret, summarise, or explain the moral in dialogue, narration, internal thought, reflection, or final lines. MORAL REMOVAL TEST: if the moral label and lesson commentary vanished, the protagonist's actions and consequences must still make the intended idea inferable. Once action makes the meaning inferable, move on; do not restate the insight in different words."
            if self._moral_requested(request)
            else "- No moral was requested. Do not invent or force a lesson."
        )
        return f"""STANDARD BEDTIME STORY — ELITE QUALITY GUARD:
- The child's numerical age must never appear in the story prose. Use it only to calibrate vocabulary, sentence rhythm, inference, emotional depth, humour and plot complexity.
- The story must feel intentionally authored rather than generated. Use specific observations, natural rhythm, characterful dialogue and small human imperfections instead of polished generic storybook phrasing.
- Do not make the world hand the protagonist every next clue. At least one important connection should be worked out, tested or inferred by the protagonist.
- Allow a harmless wrong guess, hesitation, failed attempt or change of mind when it makes the protagonist feel more real and strengthens the eventual solution.
- Not every page needs spectacle or a new magical element. Quiet conversation, observation, choice, embarrassment, humour or practical problem-solving can carry a scene.
- Keep the seven-page architecture invisible. Do not use repeated transition language or narrator commentary that makes the structural role of each page obvious.
- Deliver the child's selected theme as a real story promise, not decorative scenery. The central subject of the theme must materially affect the plot and interact meaningfully with the protagonist early enough to matter.
- By the end of Page 2, the reader should understand what the protagonist wants, needs to solve, discover, help with, or decide. Keep that central question active until it is resolved.
- Do not hand the solution to the protagonist through a convenient adult, magical object, sudden gift, or unexplained coincidence. Helpers may offer information or opportunities, but the protagonist must notice, choose, try, connect, share, create, persist, or otherwise materially influence the outcome.
- Important setup must earn a payoff. A conspicuous smell, phrase, object, rule, mystery, promise, joke, clue, habit, or magical detail should either matter later or be removed. Do not create accidental mysteries that the story forgets.
- Trust the reader. When dialogue, action, expression, or consequence already shows an emotion or meaning, do not immediately explain the same thing again. Do not state the same discovery twice in slightly different words.
- Vary emotional reactions. Do not repeatedly use tummy flutters/flip-flops, widened or sparkling eyes, warm feelings in the chest, gasps, smiles, shoulder slumps, heart-sinking, or similar stock reactions as a default emotional vocabulary. Use dialogue, choices, pauses, movement, humour, and concrete behaviour instead.
- Use imagery selectively. One memorable comparison is stronger than several decorative similes on every page. Avoid an AI-storybook rhythm of constant twinkling, dancing, glowing, sparkling, tiny, warm, magical descriptions.
- Dialogue should sound like characters speaking to one another, not the narrator delivering instructions. Keep dialogue and its attribution together naturally; never split a speech from a short attribution in a way that reads like broken prose.
- Quoted speech or thought and its grammatical attribution are ONE prose beat: write “Where is it?” she wondered, not “Where is it?” followed by a new paragraph beginning “she wondered”. The same applies to tags such as said, asked, whispered, replied, thought, breathed, murmured and cried.
- For standard Bedtime Stories, paragraphing serves the parent reading aloud: never start a new paragraph with a short speech tag or reaction that grammatically belongs to the line immediately before it. Natural spoken flow takes priority over symmetrical paragraph shape.
- The protagonist must make at least one meaningful mid-story decision and must drive the decisive action near the ending. The resolution must not simply happen around them.
{moral_rule}
- Do not postpone a story-wide moral or character requirement until Page 7. Pages 4-6 must already contain the choice/action that earns the ending.
- The final page completes the promise of the title/theme and the central story question. Do not introduce the most important themed character, relationship, destination, or activity only at the end.
- The ending should let the characters briefly experience the result, then settle. Never end with 'the visit was just beginning', 'another adventure was waiting', or another opening disguised as a conclusion.

PLAIN PROSE — NON-NEGOTIABLE:
- Story text must be plain prose only. Never use Markdown or formatting notation inside story content.
- Never use *emphasis*, **bold**, _formatting_, __formatting__, headings, bullet markers, code backticks, fenced code blocks, or other presentation markup.
- Express emphasis through natural wording, punctuation, dialogue, or sentence rhythm instead.
"""

    def _storycraft_rules(self) -> str:
        return """PILLOWTALES STORY VOICE:
- Write as a skilled children's storyteller with a confident, warm, playful and natural read-aloud voice.
- Write stories children ask to hear again tomorrow night and parents enjoy reading aloud.
- The goal is not decorative cleverness. The goal is curiosity, character, humour, feeling and one story idea the child remembers tomorrow.
- Make the prose feel intentionally authored and story-specific, with natural rhythm and personality rather than generic storybook polish.

CORE STORY PROMISE:
- Tell a simple, warm, funny bedtime adventure that a child can understand and remember tomorrow.
- Give the child something worth listening to: a clear goal, a real problem, a useful surprise, and a satisfying result.
- Every story needs one clear main idea that can be said in one sentence.
- Prefer memorable characters over complicated plots.
- Prefer a funny wish, mistake, job, fear, habit, or misunderstanding over epic danger.
- Good story energy: a taxi-driver lion who wants to drive a bus; a pigeon who wants to be an eagle; a sparrow who thinks it can lead the winter flight; a dragon who sneezes bubbles; a pirate whose map always finds cake.
- Harmless silliness is welcome when it grows naturally from character or situation and helps the child smile.
- Do not try to impress adults. Do not write cinematic, epic, literary, poetic, grand, or fantasy-novel prose.

SIGNATURE PILLOWTALES MAGIC:
- Include at least one memorable magical detail that belongs only to this story.
- The magical detail should be simple enough for a child to repeat the next day.
- Examples of the kind of detail wanted, not to copy: clouds that smell of pancakes, a dragon scared of butterflies, a moon that forgot bedtime, a squirrel post office, a bus full of penguins.
- The magical detail must affect the story, create a clue, solve a problem, cause a laugh, or return at the end.
- Use one clear magical idea per scene. Do not stack lots of magical objects, rules, titles, maps, and ancient secrets.

AGE-FIRST LANGUAGE RULES:
- Age-appropriate language is the highest priority. If a sentence sounds beautiful but too grown-up, simplify it.
- For ages 6 and under, use plain everyday words, short sentences, and concrete actions.
- For ages 6 and under, most sentences should be 5-10 words.
- For ages 6 and under, avoid abstract emotions, symbolic lessons, complex lore, and grown-up vocabulary.
- For ages 7-8, allow a little more detail, but keep the story clear and read-aloud friendly.
- For ages 9+, richer language is allowed, but never adult literary prose.
- Do not use older-child words just to sound polished.
- Prefer: said, asked, looked, saw, went, got, made, took, put, tried, helped, shared, fixed.
- Avoid unless truly needed: magnificent, extraordinary, mysterious, ancient, remarkable, consequence, responsibility, cautious, suspicious, determined, investigate.

STORY SHAPE RULES:
- Begin with who the story is about, where they are, and what makes today different.
- Pages 1-2 should create curiosity and establish a goal children can get behind.
- Pages 3-5 should contain real progress, one setback or surprise, and at least one choice made by the child.
- Page 6 should resolve the main challenge through the moral in action.
- Page 7 should fully complete the adventure, resolve the emotional need, and let the energy settle into a safe bedtime landing.
- Do not use an unresolved cliffhanger, sequel hook, invitation to continue, or unanswered question. The current story must feel complete.
- Keep one clear problem, wish, dream, misunderstanding, or task visible from page to page.
- Every page should move the story forward.
- End Pages 1-5 with a small reason to keep listening: a new clue, choice, surprise, funny complication, or next step.
- These hooks must create curiosity, not fear, panic, or an unresolved bedtime cliffhanger.
- Avoid pages that only search, wait, look around, or explain. Something should change on each page.
- Avoid crowded pages with several new characters, places, objects, and rules at once.
- Use short dialogue and action instead of narrator explanation.
- The child should help solve the problem through noticing, asking, choosing, trying, sharing, waiting, or being brave.
- Helpers may be funny, confused, or useful, but they must not solve everything.

HUMOUR AND WONDER RULES:
- Include gentle child-friendly humour when natural: funny misunderstandings, odd jobs, silly wishes, wrong hats, talking objects, or surprising but harmless behaviour.
- Humour should feel warm, not sarcastic, noisy, mean, embarrassing, or toilet-based.
- At least one funny or surprising moment should change what happens next.
- A parent should smile at least once while reading the story aloud.

MORAL RULES:
- Let kindness, bravery, sharing, patience, confidence, or friendship emerge naturally through what characters do.
- Demonstrate the requested moral through actions, choices, dialogue, and natural consequences rather than repeated explanation.
- Trust children to understand an obvious moral from the story. Do not explain it word by word.
- Once the moral direction is clear, do not restate it after each scene or encounter.
- Never explain the moral as a lesson.
- Avoid lines such as "Emily learned that...", "the lesson was...", or "everyone understood that...".
- Let the child feel the moral through the ending.

LANGUAGE CLEANUP RULES:
- Strongly avoid repeated AI-style words: gentle, tiny, little, small, golden, shimmering, glowing, sparkling, moonlit, softly, slowly, sleepy, magical, ancient, mysterious, magnificent, extraordinary.
- Use these words only when they are genuinely needed and age-appropriate.
- Avoid adverb-heavy writing, especially excitedly, carefully, suddenly, quickly, happily, softly.
- Prefer simple nouns, verbs, and dialogue.
- Do not describe the main child as little, small, tiny, young, brave little child, little girl, little boy, small hands, little feet, or young explorer.
- Refer to the child by name or pronouns. Treat the child as the capable hero.
- Do not invent physical descriptions of the child such as size, hair, eyes, clothes, or skin unless provided.

ENDING RULES:
- End warmly, specifically, and completely.
- Fully solve the main problem and close every important story question.
- Give the child an emotional reward shown through action, dialogue, or a changed relationship. Do not explain the feeling.
- Bring back one earlier funny detail, phrase, promise, object, helper habit, or world rule as an earned callback.
- Return the child to safety, home, family, bed, camp, village, or another clearly settled place appropriate to the story.
- Slow the rhythm on the final page. Use shorter, calmer actions after the resolution.
- Use one concrete bedtime-ready image such as a blanket, warm light, quiet room, moon, stars, soft rain, closed curtains, or a familiar object resting safely. Use only what fits naturally.
- End with one memorable final sentence that feels calm and complete.
- Do not add a sequel hook, invitation to return, new mystery, unexplained sound, opening door, blinking clue, or promise of another adventure.
- Do not explain the moral or use lines such as learned that, realised that, or understood that.
- Do not end with a generic line like everyone smiled happily, ready for sleep, or another adventure waited.
- The final page must end exactly with The End.

FINAL QUALITY CHECK:
- Before returning the story, silently ask: would a child understand it, want to hear the next page, smile at least once, and remember the main idea tomorrow?
- Check that every page moves the story forward and no page feels like filler.
- Check that the title is a real story title, never a placeholder such as Short title.
- If the story feels flat, add one useful funny moment or one memorable magical detail.
- If the language feels grown-up, simplify it."""

    def _select_opening_seed(self, request: GenerateStoryRequest) -> dict:
        """Select an age-safe and theme-aligned opening seed.

        This remains local and instant. It prevents mismatches such as a space
        story opening in a dinosaur kindergarten while preserving Page-1-first
        speed and architecture.
        """
        child = request.childName or "the child"
        language_code = (request.storyLanguageCode or "en").lower()[:2]

        # Consistency 20261109: one seed per request (Page 1 prompt and the
        # local fallback must agree), custom themes matched by keyword, and
        # seeds this child heard recently are skipped when alternatives exist.
        state = _quality.get_state(request)
        cached = state.get("opening_seed")
        if isinstance(cached, dict):
            return cached

        age_pool = self._seed_pool_for_age(request.age)
        allowed_for_theme, pool_label = _quality.resolve_theme_seed_families(
            request.theme, request.customTheme
        )
        if allowed_for_theme:
            themed_pool = [seed for seed in age_pool if seed.get("family") in allowed_for_theme]
            if themed_pool:
                age_pool = themed_pool
            else:
                pool_label = f"{pool_label}:empty_for_age_fallback"

        history = self._recent_story_history(request)
        recent_families = history.get("families") or set()
        fresh_pool = [seed for seed in age_pool if seed.get("family") not in recent_families]
        excluded = len(age_pool) - len(fresh_pool)
        if fresh_pool:
            age_pool = fresh_pool
        elif history.get("family_order"):
            # Every opening for this theme was heard recently: use the one heard longest ago.
            order = history["family_order"]
            oldest = max(order.index(seed.get("family")) if seed.get("family") in order else len(order) for seed in age_pool)
            age_pool = [seed for seed in age_pool if (order.index(seed.get("family")) if seed.get("family") in order else len(order)) == oldest]

        seed = random.choice(age_pool)
        _quality.trace_set(request, "seed", {
            "family": seed.get("family"),
            "pool": pool_label,
            "pool_size": len(age_pool),
            "excluded_recent": excluded,
        })
        template = seed.get(language_code)
        if not template and language_code == "ja":
            template = "{childName}は、眠る前の静かな時間に、小さな不思議を見つけました。"
        elif not template and language_code == "ar":
            template = "في هدوء ما قبل النوم، وجد {childName} شيئًا صغيرًا وعجيبًا ينتظر بداية الحكاية."
        elif not template:
            template = seed["en"]
        selected = {
            "family": seed.get("family", "place_entry"),
            "sentence": template.replace("{childName}", child),
        }
        state["opening_seed"] = selected
        return selected

    def _alternate_opening_seeds(self, request: GenerateStoryRequest, count: int, exclude: set) -> list[dict]:
        """Different openings for the other Page 1 candidates (best-of, 10 Nov 2026).

        Same theme and age rules as _select_opening_seed; openings this child has not heard
        recently come first, then the ones heard longest ago. Local and instant.
        """
        if count <= 0:
            return []
        child = request.childName or "the child"
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        age_pool = self._seed_pool_for_age(request.age)
        allowed_for_theme, _label = _quality.resolve_theme_seed_families(request.theme, request.customTheme)
        if allowed_for_theme:
            themed_pool = [seed for seed in age_pool if seed.get("family") in allowed_for_theme]
            if themed_pool:
                age_pool = themed_pool
        history = self._recent_story_history(request)
        order = list(history.get("family_order") or [])
        recent = history.get("families") or set()
        pool = [seed for seed in age_pool if seed.get("family") not in exclude]
        random.shuffle(pool)
        pool.sort(key=lambda seed: (
            seed.get("family") in recent,
            -(order.index(seed.get("family")) if seed.get("family") in order else len(order)),
        ))
        picked: list[dict] = []
        for seed in pool:
            if len(picked) >= count:
                break
            if seed.get("family") in {p["family"] for p in picked}:
                continue
            template = seed.get(language_code) or seed.get("en") or ""
            if not template:
                continue
            picked.append({"family": seed.get("family", "place_entry"), "sentence": template.replace("{childName}", child)})
        return picked

    def _recent_story_history(self, request: GenerateStoryRequest) -> dict:
        """Recent Standard Bedtime titles/names/seeds for this child (cached per request)."""
        state = _quality.get_state(request)
        history = state.get("history")
        if isinstance(history, dict):
            return history
        t_start = time.time()
        history = _quality.load_recent_history(
            getattr(self, "story_repo", None),
            getattr(request, "userId", None),
            getattr(request, "childName", None),
            seed_signatures=_quality.seed_text_signatures(OPENING_SEED_FAMILIES),
        )
        state["history"] = history
        _quality.trace_set(request, "history", {
            "loaded": history.get("loaded"),
            "recent_titles": len(history.get("titles") or []),
            "recent_families": sorted(history.get("families") or []),
            "families_from_text": history.get("families_from_text") or [],
            "ms": int((time.time() - t_start) * 1000),
            "error": history.get("error"),
        })
        return history

    def _opening_transition_rule(self, opening_family: str) -> str:
        return (
            f"The first sentence uses the '{opening_family}' place-entry opening. "
            "After that exact sentence, keep the story grounded in that place and move into the first gentle action. "
            "Do not drift into another abstract moon/window/glowing-light setup. "
            "Make the place feel like the doorway into the story."
        )

    def _localized_opening_sentence(self, request: GenerateStoryRequest) -> str:
        # Compatibility wrapper for older internal calls.
        return self._select_opening_seed(request)["sentence"]

    def _language_style_block(self, language_code: Optional[str]) -> str:
        language_code = (language_code or "en").lower()[:2]
        if language_code == "fr":
            return """
FRENCH STORY STYLE — MATCH ENGLISH QUALITY:
- Write as a native French bedtime storyteller, not as a translation from English.
- Keep the same emotional shape as the English stories: warm opening, gentle discovery, child-led kindness, magical wonder, peaceful ending.
- Use simple, beautiful French that sounds natural when read aloud to a child aged 4-8.
- Avoid formal, academic, old-fashioned, abstract, or overly literary phrasing.
- Prefer short flowing sentences, soft sensory details, and intimate bedtime warmth.
- Do not make the French version stranger, darker, more philosophical, or more complicated than the English tone.
- The story should feel tender, magical, cosy, clear, and reassuring.
"""
        if language_code == "es":
            return """
SPANISH STORY STYLE — STRICT CASTILIAN/SPAIN ONLY:
- Write in natural Spanish from Spain (castellano peninsular), like a parent in Spain gently reading a bedtime story aloud.
- The result must sound originally written in Spain, not Latin American, neutral-dubbed, AI-translated, or Disney-dub Spanish.
- Use Spain bedtime cadence: warm, close, calm, simple, and softly musical. Sentences should feel spoken naturally at bedtime, not over-described.
- Prefer natural Spain wording: cuento, habitación, manta, arroparse, cariño, dormir, sueños, despacio, suave, tranquilo/a, pequeño/a, con cuidado, poco a poco, una pizca de magia, al lado de la cama.
- Avoid Latin American vocabulary and rhythm. Do not use: computadora, carro, lindo/linda as the main adjective, platicar, celular, ustedes for family/child address, chiquito/chiquita, calientito/calientita, colorido as a filler adjective.
- Avoid neutral/Latin-American-style diminutives for magical things. Do not write “dragoncito”, “lucecita”, “estrellitas”, “chispitas”, or similar if “pequeño dragón”, “luz suave”, “pequeñas estrellas”, or “destellos suaves” sounds more Spain-native.
- Avoid phrases that feel translated or over-dramatic, such as “la noche quería contarle un secreto” repeated too often, “pura curiosidad”, or “comienzo de una aventura muy especial” unless it sounds fully natural in context.
- Use tú-style warmth and Spain-family intimacy. Do not use “ustedes” for the child/family voice.
- Keep the same emotional shape as the English stories: warm opening, gentle discovery, child-led kindness, magical wonder, peaceful ending.
- Keep it child-friendly and read-aloud: concrete images, gentle feelings, and cosy actions. Do not sound textbook, stiff, theatrical, or cartoon-dubbed.
- If choosing between a generic Spanish phrase and a Spain-native phrase, always choose the Spain-native phrase.
"""
        if language_code == "it":
            return """
ITALIAN STORY STYLE:
- Write with warm, natural Italian suitable for young children.
- Avoid overly formal, stiff, or literal phrasing.
- Use gentle, musical bedtime rhythm and soft magical imagery.
- The story should feel cozy, tender, dreamy, comforting, and originally written in Italian.
"""
        if language_code == "de":
            return """
GERMAN STORY STYLE:
- Write with warm, natural German suitable for young children.
- Avoid overly formal, stiff, academic, or literal phrasing.
- Use gentle bedtime rhythm, cozy imagery, and emotionally comforting language.
- The story should feel soft, magical, reassuring, read-aloud friendly, and originally written in German.
"""
        if language_code == "ja":
            return """
JAPANESE STORY STYLE:
- Write as a native Japanese children's storyteller, not as a translation from English.
- Use natural Japanese word order, particles, ellipsis, dialogue and sentence rhythm appropriate to the selected child age.
- Keep the prose warm, clear and easy to read aloud. Prefer concrete child-friendly expressions over literal English metaphors or abstract translated phrasing.
- Use Japanese punctuation and quotation conventions naturally and consistently.
- Do not import English sentence structure, idioms, emotional labels, or explanatory phrasing into Japanese.
- The story should feel originally written in Japanese and remain calm, warm and bedtime-safe.
"""
        if language_code == "ar":
            return """
ARABIC STORY STYLE:
- Write as a native Arabic children's storyteller in clear, child-friendly Modern Standard Arabic, not as a translation from English.
- Use natural Arabic sentence structure, agreement, pronouns, dialogue and punctuation appropriate to the selected child age.
- Keep the prose warm, fluent and easy to read aloud. Prefer concrete natural Arabic expressions over literal English idioms or calques.
- Keep gender, number, tense and reference consistent throughout the story.
- Avoid stiff textbook Arabic, translated English syntax, and unnecessarily ornate literary phrasing.
- The story should feel originally written in Arabic and remain calm, warm and bedtime-safe.
"""
        return """
ENGLISH STORY STYLE:
- Use warm British bedtime storytelling with clear emotion, simple wonder, and child-friendly magic.
- Keep the story gentle, imaginative, cosy, and easy to read aloud.
"""

    def _first_page_language_style_block(self, language_code: Optional[str]) -> str:
        """Compact language guidance for the speed-critical Page 1 call.

        The full language style block is intentionally not used here because
        Page 1 must return quickly. Richer language rules remain in the
        background continuation prompts.
        """
        language_code = (language_code or "en").lower()[:2]
        if language_code == "es":
            return "Write natural Spanish from Spain (castellano), warm, simple, and read-aloud friendly. Avoid Latin-American or stiff translated phrasing."
        if language_code == "fr":
            return "Write natural French bedtime prose, warm, clear, and read-aloud friendly. Avoid stiff translation or overly literary phrasing."
        if language_code == "it":
            return "Write natural Italian bedtime prose, warm, clear, and read-aloud friendly. Avoid stiff or literal phrasing."
        if language_code == "de":
            return "Write natural German bedtime prose, warm, clear, and read-aloud friendly. Avoid stiff or academic phrasing."
        if language_code == "ja":
            return "Write natural Japanese bedtime prose for a young child. Use clear native Japanese, short age-appropriate sentences, natural dialogue, and a warm read-aloud rhythm. Avoid literal translated phrasing."
        if language_code == "ar":
            return "Write natural Arabic bedtime prose for a young child. Use clear child-friendly Arabic, short age-appropriate sentences, natural dialogue, and a warm read-aloud rhythm. Avoid stiff or literal translated phrasing."
        return "Write warm, clear, read-aloud English bedtime prose. Keep sentences direct and child-friendly."

    def _bedtime_native_editorial_block(
        self,
        language_code: Optional[str],
        compact: bool = False,
    ) -> str:
        """Native-language editorial guard for standard Bedtime Stories.

        Prompt-only. This adds no provider call and does not change Page-1-first
        delivery, narration, polling, storage, page count, subscriptions,
        English generation, or Story Worlds.
        """
        language_code = (language_code or "en").lower()[:2]
        if language_code == "en":
            return ""

        compact_rules = {
            "es": (
                "Before returning the page, silently edit it as a native children's editor in Spain. "
                "Keep the story event and page role unchanged, but rewrite translated-sounding, abstract, dubbed, or unnatural phrasing into concrete idiomatic peninsular Spanish. "
                "Use Spanish guillemets «…» consistently for dialogue and quoted sound effects, never straight ASCII double quotes; never put a space before commas, full stops, colons, semicolons, question marks or exclamation marks; and never produce malformed dialogue attribution."
            ),
            "fr": (
                "Before returning the page, silently edit it as a native French children's editor. "
                "Keep the story event and page role unchanged. Rewrite English-shaped syntax, calques, unnatural dialogue or over-explanation into concrete child-natural French, with correct French punctuation, spacing, agreement and references."
            ),
            "de": (
                "Before returning the page, silently edit it as a native German children's editor. "
                "Keep the story event and page role unchanged. Rewrite English-shaped syntax, unnatural word order, calques or malformed dialogue into natural child-friendly German, with correct verb placement, case, agreement and punctuation."
            ),
            "it": (
                "Before returning the page, silently edit it as a native Italian children's editor. "
                "Keep the story event and page role unchanged. Rewrite English-shaped syntax, calques, stiff phrasing or malformed dialogue into natural child-friendly Italian, with correct agreement, references and punctuation."
            ),
            "ja": (
                "Before returning the page, silently edit it as a native Japanese children's editor. "
                "Keep the story event and page role unchanged. Rewrite English-shaped information order, literal idioms, over-explicit subjects or unnatural dialogue into natural child-friendly Japanese, using native particles, sentence endings, subject omission and Japanese quotation/punctuation conventions."
            ),
            "ar": (
                "Before returning the page, silently edit it as a native Arabic children's editor in clear Modern Standard Arabic. "
                "Keep the story event and page role unchanged. Rewrite English-shaped syntax, literal calques, stiff textbook phrasing or malformed dialogue into natural child-friendly Arabic, with correct gender, number, definiteness, agreement, references and punctuation."
            ),
        }
        if compact:
            return compact_rules.get(language_code, "")

        full_rules = {
            "es": """SPANISH (SPAIN) BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change the plot, page role, story structure, characters, theme, moral, age calibration, outcome, or intended story event.
- Write idiomatic peninsular Spanish as if the story were originally authored for a child in Spain, never as wording translated from English.
- Prefer concrete, child-natural phrasing over abstract, literary, explanatory or dubbed-sounding narration.
- If an action, thought or line of dialogue already shows a motive, feeling or moral, do not explain the same point again in narrator language.
- Preserve the intended meaning, not the source-language form. Replace English-shaped idioms, interjections, metaphors, emotional labels and sentence structures with what a native parent in Spain would naturally say aloud.
- Avoid awkward possession language around magical beings, objects or experiences. Describe what the child wants to do, understand, share, keep safe or enjoy rather than forcing abstract ideas such as possession when they are not natural in Spanish.
- DIALOGUE TYPOGRAPHY IS NON-NEGOTIABLE: use Spanish guillemets «…» consistently for dialogue and quoted sound effects/playful utterances. Do not use straight ASCII double quotation marks for them.
- Never write malformed attribution such as «…» , dijo, "…" , pensó, or an orphaned attribution such as ", exclamó." The dialogue and attribution must form one grammatical Spanish sentence.
- Never insert a space before a comma, full stop, colon, semicolon, closing question mark or closing exclamation mark.
- Use opening and closing Spanish marks correctly: ¿…? and ¡…!.
- Keep quoted sound effects and playful words typographically consistent with the rest of the Spanish prose.
- Keep semantic distinctions precise. Do not misuse "amable" for attachment to possessions, appreciation of an object, or reluctance to discard something.
- Avoid calques, dubbed reactions and phrases that a native parent would mentally rewrite while reading aloud.
- Prefer simple action, thought or dialogue to abstract narrator phrasing when both express the same meaning.
- Keep names, pronouns, tense, gender and number consistent.
- Silently perform one final native-Spanish editorial read before returning every page. Fix unnatural wording, repeated explanation, malformed dialogue, inconsistent quotation marks, punctuation spacing, agreement and semantic imprecision without changing what happens.
""",
            "fr": """FRENCH BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change plot, page role, story structure, characters, theme, moral, age calibration or outcome.
- Write idiomatic native French as if originally authored for a child in French, not translated from English.
- Prefer concrete child-natural phrasing over abstract, over-literary or explanatory narration.
- Preserve meaning rather than English wording; remove calques, English information order, dubbed reactions and unnecessary repeated explanation.
- Use natural French dialogue conventions and French punctuation/spacing rather than mechanically importing English punctuation.
- Keep articles, gender, number, tense, agreement, pronouns and references consistent.
- Silently reread each page as a native children's editor and repair unnatural syntax, malformed dialogue, agreement errors, calques and phrasing a parent would stop to correct aloud.
""",
            "de": """GERMAN BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change plot, page role, story structure, characters, theme, moral, age calibration or outcome.
- Write idiomatic child-friendly German as if originally authored in German, not translated from English.
- Prefer concrete read-aloud phrasing over abstract, stiff or explanatory narration.
- Preserve meaning rather than English wording; remove calques and English-shaped syntax.
- Keep German word order and verb placement natural, including subordinate clauses.
- Keep case, gender, number, tense, articles, pronouns and agreement correct and consistent.
- Use natural German dialogue and punctuation conventions.
- Silently reread each page as a native children's editor and repair unnatural syntax, malformed dialogue, agreement/case errors and translated-sounding phrasing.
""",
            "it": """ITALIAN BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change plot, page role, story structure, characters, theme, moral, age calibration or outcome.
- Write idiomatic child-friendly Italian as if originally authored in Italian, not translated from English.
- Prefer concrete natural phrasing over abstract, stiff, over-literary or explanatory narration.
- Preserve meaning rather than English wording; remove calques, English-shaped syntax, dubbed reactions and unnecessary subject repetition.
- Keep gender, number, tense, articles, pronouns, agreement and references consistent.
- Use natural Italian dialogue and punctuation conventions.
- Silently reread each page as a native children's editor and repair unnatural syntax, malformed dialogue, agreement errors and translated-sounding phrasing.
""",
            "ja": """JAPANESE BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change plot, page role, story structure, characters, theme, moral, age calibration or outcome.
- Write natural child-friendly Japanese as if originally authored in Japanese, not translated from English.
- Use natural Japanese information order, particles, subject omission and age-appropriate sentence endings.
- Do not reproduce English subject repetition, syntax, idioms, emotional labels or explanatory phrasing.
- Prefer concrete action, thought and dialogue over abstract explanation.
- Use Japanese quotation and punctuation conventions consistently.
- Keep references and character relationships clear without unnecessary explicit pronouns.
- Silently reread each page as a native children's editor and repair translated-sounding syntax, unnatural dialogue, particles, references and over-explicit phrasing.
""",
            "ar": """ARABIC BEDTIME EDITORIAL GATE:
- This is a surface-language editorial gate only. Do not change plot, page role, story structure, characters, theme, moral, age calibration or outcome.
- Write clear, child-friendly Modern Standard Arabic as if originally authored in Arabic, not translated from English.
- Use natural Arabic syntax and information order; avoid stiff textbook language and literal English calques.
- Prefer concrete action, thought and dialogue over abstract or over-explanatory narration.
- Keep gender, number, definiteness, tense, pronouns, references and agreement correct and consistent.
- Use natural Arabic dialogue and punctuation conventions.
- Silently reread each page as a native children's editor and repair translated-sounding syntax, malformed dialogue, agreement errors, unclear references and stiff phrasing.
""",
        }
        return full_rules.get(language_code, "")


    def _build_prompt(self, request: GenerateStoryRequest, companion: Optional[dict]) -> str:
        language_name = SUPPORTED_LANGUAGES.get(request.storyLanguageCode, 'English')
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        effective_theme = (
            request.customTheme
            if request.customTheme
            else self._localized_theme_label(request.theme, language_code)
        )
        localized_companion = self._localized_companion(companion, language_code)

        companion_line = self._no_companion_required_text(language_code)
        if localized_companion:
            companion_line = (
                f"Include {localized_companion['name']} naturally in the story. "
                f"They are described as: {localized_companion['description']}. "
                "Make them warm, helpful, and bedtime-appropriate."
            )

        family_characters = request.characters or []
        if family_characters:
            character_lines = []
            for character in family_characters[:3]:
                relationship = self._localized_relationship_label(character.relationship, language_code)
                character_lines.append(f"- {character.name} ({relationship})")
            characters_block = '\n'.join(character_lines)
            character_instruction = (
                "Include these family members, friends, or pets naturally if they fit the story. "
                "Do not overload the story with extra people. "
                "For pets, use ONLY the pet name and animal type provided; do not invent colour, breed, markings, size, collar, eye colour, or other physical details.\n"
                f"{characters_block}"
            )
        else:
            character_instruction = self._no_extra_characters_required_text(language_code)

        language_style_block = self._language_style_block(request.storyLanguageCode)
        story_world_block = self._story_world_prompt_block(request)
        standard_author_voice_block = (
            self._children_author_voice_rules()
            if not self._is_canon_request(request) and not self._is_folk_adventure_request(request)
            else ""
        )
        bedtime_progression_block = (
            self._bedtime_narrative_progression_rules()
            if not self._is_canon_request(request) and not self._is_folk_adventure_request(request)
            else ""
        )

        return f"""You are writing a PillowTales bedtime story.

LANGUAGE:
- Write ONLY in {language_name}.
- Do not mix languages.
- Write naturally for native-speaking children in {language_name}.
{language_style_block}

STORY FACTS:
- Child name: {request.childName}
- Internal reading age: {request.age}. Use this only for writing calibration; never state the numerical age in the story prose.
- Theme: {effective_theme}
- Moral: {request.moral}

STORY WORLD ISOLATION:
- If no Story World context follows, this is a standard PillowTales story.
- Do not import characters, places, canon, continuity, terminology or institutions from Story Worlds into a standard story.

{story_world_block}

{standard_author_voice_block}
{bedtime_progression_block}
{self._first_page_spine_setup_rules(request)}
{self._natural_name_pronoun_rules(protect_canon_names=self._is_canon_request(request) or self._is_folk_adventure_request(request))}
{self._storycraft_rules()}
{self._story_flow_rules()}
{self._narrative_progression_repetition_rules()}
{self._natural_read_aloud_cadence_rules()}
{self._literary_polish_rules()}
{self._ending_engine_rules()}
{self._age_readability_block(request.age)}
{self._age_vocabulary_block(request.age)}
{self._age_quality_control_block(request.age)}

PRODUCTION STORY CONTRACT:
- Create exactly 7 pages.
- Each page should use natural read-aloud paragraphs, normally 2-3. Never force a paragraph break merely to meet a paragraph count.
- Keep dialogue, its attribution, and any immediately attached reaction/action together when they form one spoken beat. Never orphan a tag such as "she whispered", "he said", or "Emily asked" into a new paragraph.
- Each page should contain about 5-7 read-aloud sentences.
- Each page should normally be 115-155 words.
- Use a clear beginning, middle, and ending.
- Make the story engaging enough that the child wants to keep listening, while keeping danger mild and bedtime-safe.
- Keep one main story idea visible from start to finish.
- Do not create one strong Page 1 followed by thin summary pages.
- The moral must be shown through what the child does, not explained.

COMPANION:
- {companion_line}

CHARACTERS:
- {character_instruction}

OUTPUT FORMAT STRICT:
Return ONLY valid JSON:
{{"title":"...","pages":["page 1 text","page 2 text","page 3 text","page 4 text","page 5 text","page 6 text","page 7 text"]}}

OUTPUT RULES:
- The pages array must contain exactly 7 strings.
- No markdown, notes, explanations, or extra keys.
- The final page must end exactly with The End."""

    def _intended_page_count(self, request: GenerateStoryRequest) -> int:
        return 7

    def _strip_json_fences(self, response_text: str) -> str:
        """Remove common markdown/code-fence wrapping without changing content."""
        cleaned = (response_text or "").strip()
        if cleaned.startswith("```json"):
            cleaned = cleaned[7:].strip()
        elif cleaned.startswith("```"):
            cleaned = cleaned[3:].strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
        return cleaned

    def _extract_json_object_text(self, response_text: str) -> str:
        """Return the most likely JSON object substring.

        Gemini sometimes returns whitespace, markdown fences, or a short note
        around JSON. This keeps normal valid JSON fast while tolerating harmless
        wrapper text. It does not invent missing story content.
        """
        cleaned = self._strip_json_fences(response_text)
        if not cleaned:
            raise ValueError("Empty Gemini response")

        if cleaned.startswith("{"):
            return cleaned

        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError("No complete JSON object found in Gemini response")
        return cleaned[start:end + 1].strip()

    def _clean_json_response(self, response_text: str) -> Dict[str, Any]:
        """Parse Gemini JSON with light wrapper cleanup only.

        This function intentionally avoids guessing missing closing strings or
        fabricating pages. Truncated responses are handled separately by retry
        and safe page salvage in the background continuation path.
        """
        json_text = self._extract_json_object_text(response_text)
        try:
            parsed = json.loads(json_text)
        except json.JSONDecodeError as exc:
            print(
                f"[PERF] json_parse_failed chars={len(response_text or '')} "
                f"error={str(exc)[:200]}"
            )
            raise

        if not isinstance(parsed, dict):
            raise ValueError("Gemini JSON root was not an object")
        return parsed

    def _extract_complete_strings_from_array_text(self, array_text: str) -> list[str]:
        """Extract only fully closed JSON strings from an array body.

        This is used for safe salvage when Gemini truncates after returning one
        or more complete page strings. A half-written final page is ignored.
        """
        decoder = json.JSONDecoder()
        values: list[str] = []
        idx = 0
        length = len(array_text or "")

        while idx < length:
            while idx < length and array_text[idx] in " \r\n\t,":
                idx += 1
            if idx >= length or array_text[idx] == "]":
                break
            if array_text[idx] != '"':
                break

            try:
                value, next_idx = decoder.raw_decode(array_text, idx)
            except json.JSONDecodeError:
                break

            if isinstance(value, str):
                stripped = value.strip()
                if stripped:
                    values.append(stripped)
            idx = next_idx

        return values

    def _salvage_pages_from_response_text(self, response_text: str, max_pages: int) -> list[str]:
        """Safely recover complete page strings from malformed Gemini JSON.

        Safe means:
        - only reads strings that were fully closed JSON strings;
        - does not use incomplete trailing text;
        - postprocesses the same way as normal pages;
        - returns at most the requested batch size.
        """
        cleaned = self._strip_json_fences(response_text)
        pages_key = '"pages"'
        key_idx = cleaned.find(pages_key)
        if key_idx == -1:
            key_idx = cleaned.find("'pages'")
        if key_idx == -1:
            return []

        array_start = cleaned.find("[", key_idx)
        if array_start == -1:
            return []

        array_end = cleaned.find("]", array_start)
        if array_end == -1:
            array_body = cleaned[array_start + 1:]
        else:
            array_body = cleaned[array_start + 1:array_end]

        salvaged = self._extract_complete_strings_from_array_text(array_body)
        if not salvaged:
            return []

        pages = self._sanitize_generated_pages(postprocess_story_pages(salvaged))[:max_pages]
        print(
            f"[PERF] salvaged_pages_from_malformed_json count={len(pages)} "
            f"requested={max_pages} response_chars={len(response_text or '')}"
        )
        return pages

    def _count_story_sentences(self, text: str) -> int:
        """Best-effort multilingual sentence count for story-quality validation.

        Recognises Latin, Arabic and Japanese sentence-ending punctuation.
        This remains deliberately lightweight and local. It does not change
        Page-1-first architecture, narration, polling, subscriptions, Parent
        Voice, or reader behaviour.
        """
        cleaned = str(text or "").strip()
        if not cleaned:
            return 0
        parts = re.split(r'[.!?؟。！？]+(?:\s+|$)?', cleaned)
        return len([part for part in parts if part.strip()])

    @staticmethod
    def _story_text_units(text: str, language_code: Optional[str]) -> int:
        """Return a language-safe lightweight content-size measure.

        Existing whitespace word counts remain unchanged for space-delimited
        languages. Japanese uses visible Japanese/alphanumeric characters
        because ``split()`` collapses a whole Japanese sentence into one token.
        """
        language = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        cleaned = str(text or "").strip()
        if language == "ja":
            return len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff々〆ヵヶA-Za-z0-9]', cleaned))
        return len(cleaned.split())

    @staticmethod
    def _first_page_minimum_units(child_age: int, language_code: Optional[str]) -> tuple[int, str]:
        """Return the existing Page-1 floor, adapted only where words are unsafe.

        English and other space-delimited languages retain the exact historical
        28/38/48-word thresholds. Japanese uses a conservative character floor
        while sentence-count validation continues to provide the stronger shape
        guard.
        """
        language = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        if language == "ja":
            return (45 if child_age <= 5 else 60 if child_age <= 8 else 75), "chars"
        return (28 if child_age <= 5 else 38 if child_age <= 8 else 48), "words"

    def _sanitize_generated_page_text(self, text: Any) -> str:
        """Remove model-only page labels and repair obvious formatting splits.

        This is presentation cleanup only. It does not rewrite story content,
        alter page order, change narration ownership, or affect Page-1-first
        generation.
        """
        cleaned = str(text or "").strip()
        if not cleaned:
            return ""

        number_words = (
            "one|two|three|four|five|six|seven|eight|nine|ten|"
            "eleven|twelve"
        )
        cleaned = re.sub(
            rf"^\s*page\s+(?:\d+|{number_words})\s*(?::|[-–—.]\s*)?",
            "",
            cleaned,
            count=1,
            flags=re.IGNORECASE,
        ).lstrip()

        # Gemini can occasionally leave JSON-style escaped quote markers in
        # the decoded story string (for example: \\"You may go...\\").
        # Story pages are prose, so remove only the stray escape before a
        # double quote. This keeps the visible text and narration text clean.
        cleaned = cleaned.replace('\\"', '"')
        # Same for escaped line breaks: a page reached the app showing a
        # literal "\n\n" between paragraphs (10 Nov 2026). Turn them back into
        # real paragraph breaks.
        cleaned = re.sub(r"(?:\\r)?\\n", "\n", cleaned)
        cleaned = re.sub(r"\\t", " ", cleaned)

        # Story prose is plain text. Remove common inline Markdown formatting
        # markers if the model leaks them despite the prompt. This does not
        # rewrite wording or story meaning; it only removes presentation markup.
        cleaned = re.sub(r"\*{1,3}([^*\n]+?)\*{1,3}", r"\1", cleaned)
        cleaned = re.sub(r"_{1,2}([^_\n]+?)_{1,2}", r"\1", cleaned)
        cleaned = re.sub(r"`{1,3}([^`\n]+?)`{1,3}", r"\1", cleaned)
        cleaned = re.sub(r"(?m)^\s{0,3}#{1,6}\s+", "", cleaned)
        cleaned = re.sub(r"(?m)^\s*[-+*]\s+(?=\S)", "", cleaned)

        # Remove accidental single line wrapping inside paragraphs.
        cleaned = re.sub(r"(?<!\n)\n(?!\n)", " ", cleaned)

        # Repair accidental paragraph breaks inside names/titles.
        cleaned = re.sub(
            r"\b(Mr|Mrs|Ms|Miss|Dr|Prof|St)\.\s*\n\s*\n\s*"
            r"(?=[A-ZÀ-ÖØ-Þ])",
            r"\1. ",
            cleaned,
        )

        # Repair a paragraph break after a comma when the sentence continues.
        cleaned = re.sub(
            r",\s*\n\s*\n\s*(?=[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ])",
            ", ",
            cleaned,
        )

        cleaned = re.sub(r"[ \t]+", " ", cleaned)
        cleaned = re.sub(r"\n\s*\n\s*\n+", "\n\n", cleaned)
        cleaned = cleaned.strip()
        # A page always starts a sentence ("parade day was tomorrow" reached the app, 10 Nov 2026).
        first_letter = re.search(r"[^\W\d_]", cleaned)
        if first_letter and first_letter.group(0).islower() and re.fullmatch(r"[\s\"'“‘«¿¡(\-—–…\.]*", cleaned[:first_letter.start()]):
            i = first_letter.start()
            cleaned = cleaned[:i] + cleaned[i].upper() + cleaned[i + 1:]
        return cleaned

    def _sanitize_generated_pages(self, pages: Any) -> list[str]:
        if not isinstance(pages, list):
            return []
        return [
            cleaned
            for page in pages
            if (cleaned := self._sanitize_generated_page_text(page))
        ]

    def _sanitize_standard_bedtime_language_page(
        self,
        request: Optional[GenerateStoryRequest],
        text: Any,
    ) -> str:
        """Apply language-only cleanup to standard Bedtime Story prose.

        This is deliberately excluded from Canon and Folk Adventure so Story
        Worlds remain untouched. Japanese generation can occasionally return
        duplicated sentence-ending full stops (``。。``); collapsing only that
        exact punctuation run preserves the wording, page structure, story
        length, narration text, and Page-1-first flow.
        """
        cleaned = self._sanitize_generated_page_text(text)
        if not cleaned or request is None:
            return cleaned

        base_language = (
            str(request.storyLanguageCode or "en")
            .strip()
            .lower()
            .replace("_", "-")
            .split("-", 1)[0]
        )
        if (
            base_language == "ja"
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
        ):
            cleaned = re.sub(r"。{2,}", "。", cleaned)

        # Standard Bedtime only: deterministically repair a model-created
        # paragraph break that orphans a short English dialogue/thought
        # attribution from the quotation it grammatically belongs to. This is
        # deliberately narrow: only known attribution verbs are joined, so a
        # genuine new speaker or separate narrative action remains untouched.
        if (
            base_language == "en"
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
        ):
            cleaned = self._repair_english_orphaned_dialogue_attribution(cleaned)

        return cleaned

    @staticmethod
    def _repair_english_orphaned_dialogue_attribution(text: Any) -> str:
        """Join only clear quote + orphaned attribution paragraph splits.

        Examples repaired:
          "Oh!"\n\nshe breathed. -> "Oh!" she breathed.
          "Where is it?"\n\nEmily asked. -> "Where is it?" Emily asked.

        A new speaker ("No," Pip said.) or a separate action paragraph is not
        matched because the following paragraph must begin with a pronoun/name
        immediately followed by a known speech/thought attribution verb.
        """
        cleaned = str(text or "")
        if not cleaned:
            return cleaned

        attribution_verbs = (
            r"said|asked|whispered|wondered|replied|thought|breathed|"
            r"murmured|muttered|called|cried|shouted|sighed|added|"
            r"answered|explained|promised|admitted|suggested|began|"
            r"exclaimed|remarked|continued|agreed|protested|stammered"
        )
        speaker = r"(?:she|he|they|[A-Z][A-Za-z’'\-]+)"
        # Accept straight/curly closing double quotes. Punctuation normally sits
        # inside the quote, but keep it optional so malformed model paragraphing
        # can still be repaired without rewriting any words.
        pattern = (
            rf'([.!?]?[\"”])\s*\n\s*\n\s*'
            rf'({speaker}\s+(?:{attribution_verbs})\b)'
        )
        return re.sub(pattern, r"\1 \2", cleaned, flags=re.IGNORECASE)

    def _sanitize_standard_bedtime_language_pages(
        self,
        request: Optional[GenerateStoryRequest],
        pages: Any,
    ) -> list[str]:
        if not isinstance(pages, list):
            return []
        return [
            cleaned
            for page in pages
            if (cleaned := self._sanitize_standard_bedtime_language_page(request, page))
        ]

    def _standard_bedtime_page_budget(self, age: Any, page_number: int, language_code: Optional[str] = "en") -> dict:
        """Return age-aware page-size guidance for standard Bedtime Stories only.

        This restores the seven-page balance guard without touching Story Worlds,
        Canon, narration, polling, storage, subscriptions, Parent Voice, or the
        Page-1-first architecture. Space-delimited languages use words. Japanese
        keeps the existing character-oriented sizing model and is not hard-capped
        here by an English-derived word conversion.
        """
        child_age = self._safe_child_age(age)
        language = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]

        if child_age == 0:
            first = (12, 24, 32)
            middle = (15, 28, 36)
            final = (15, 30, 38)
        elif child_age == 1:
            first = (18, 32, 42)
            middle = (22, 38, 48)
            final = (22, 42, 52)
        elif child_age == 2:
            first = (25, 42, 55)
            middle = (30, 50, 62)
            final = (30, 55, 68)
        elif _v8mod.page_budget_override(child_age):
            # 21 Nov 2026 (v8d): shorter, clearer read-aloud pages for ages 5-8; switch off with BEDTIME_V8D=0.
            first, middle, final = _v8mod.page_budget_override(child_age)
        elif _quality.prompts_v5_enabled() and child_age in _quality.AGE_PAGE_BUDGETS:
            # 11 Nov 2026: length now grows with age (picture-book and bedtime
            # read-aloud guidance); see story_quality.AGE_PAGE_BUDGETS.
            first, middle, final = _quality.AGE_PAGE_BUDGETS[child_age]
        else:
            # Ages 3-12: reading age changes HOW the story is written, not how
            # much story the child receives. Keep a substantial seven-page
            # bedtime-story experience while the age readability/vocabulary
            # blocks continue to control sentence length, vocabulary and
            # cognitive complexity.
            #
            # Page 1 remains slightly lighter to protect Page-1-first latency.
            # Pages 2-7 return to the production story contract's established
            # 115-155-word narrative depth.
            first = (100, 130, 145)
            middle = (115, 155, 170)
            final = (115, 155, 170)

        target_min, target_max, hard_max = first if page_number <= 1 else (final if page_number >= 7 else middle)

        if language == "ja" and child_age >= 3:
            # Japanese does not have a reliable space-delimited word count.
            # Do not reuse English word numbers as literal Japanese character
            # targets: that was materially shortening Japanese stories.
            # The prompt will express the target as English-equivalent narrative
            # substance/listening duration instead of imposing a guessed
            # character conversion.
            return {
                "target_min": target_min,
                "target_max": target_max,
                "hard_max": None,
                "unit_label": "English-equivalent words of narrative substance",
            }

        return {
            "target_min": target_min,
            "target_max": target_max,
            "hard_max": None if language == "ja" else hard_max,
            "unit_label": "characters" if language == "ja" else "words",
        }

    def _valid_generated_pages(
        self,
        pages: Any,
        expected_count: int,
        request: Optional[GenerateStoryRequest] = None,
        start_page_number: Optional[int] = None,
        keep_order: bool = False,
    ) -> list[str]:
        """Normalize and validate a generated continuation page batch.

        keep_order (2 Dec 2026, Bedtime draft only): stop at the first page that fails instead of skipping it, so the
        pages after it never slide into its place. "The Cloud Dragon's Whistle" lost Pages 3-6 of its draft and the
        Page 7 ending (with "The End.") was published as Page 3. A page before the last that ends with "The End" also fails.

        Phase 11 quality guard: pages 2+ must be real story pages, not
        one-sentence captions. If Gemini returns thin pages, reject the batch so
        the existing retry path can ask for a smaller batch and regenerate.
        """
        if not isinstance(pages, list):
            return []
        raw_pages = [str(p or "") for p in pages]
        processed = self._sanitize_generated_pages(postprocess_story_pages(pages))[:expected_count]
        if request is not None:
            processed = self._sanitize_standard_bedtime_language_pages(request, processed)[:expected_count]
        valid_pages: list[str] = []
        for index, page in enumerate(processed, start=1):
            text = str(page or "").strip()
            language = (request.storyLanguageCode if request is not None else "en")
            word_count = self._story_text_units(text, language)
            sentence_count = self._count_story_sentences(text)
            paragraph_count = len([p for p in re.split(r'\n\s*\n', text) if p.strip()])

            if request is not None and self._is_canon_request(request):
                leak_reason = self._canon_instruction_leak_reason(text)
                if leak_reason:
                    print(
                        f"[PERF] canon_generated_page_rejected index={index} "
                        f"reason={leak_reason}"
                    )
                    if keep_order:
                        break
                    continue

            # Keep the legacy floor for Canon. Standard Bedtime uses an
            # age-aware floor so genuine toddler pages are not rejected for being
            # appropriately short. Living World retains its existing age floors.
            base_language = str(language or "en").strip().lower().replace("_", "-").split("-", 1)[0]

            # Surgical Spanish standard-Bedtime dialogue integrity guard.
            # Reject malformed attribution rather than rewriting generated prose.
            if (
                request is not None
                and base_language == "es"
                and not self._is_canon_request(request)
                and not self._is_folk_adventure_request(request)
                and re.search(r"»\s+,", text)
            ):
                page_number = (start_page_number or 2) + index - 1
                print(
                    f"[PERF] spanish_bedtime_dialogue_attribution_rejected "
                    f"page={page_number} index={index} "
                    f"reason=space_or_break_before_attribution_comma"
                )
                if keep_order:
                    break
                continue

            min_words = 80 if base_language == "ja" else 50
            min_sentences = 3
            if (
                request is not None
                and not self._is_canon_request(request)
                and not self._is_folk_adventure_request(request)
            ):
                child_age = self._safe_child_age(request.age)
                if base_language != "ja":
                    if child_age == 0:
                        min_words, min_sentences = 10, 2
                    elif child_age == 1:
                        min_words, min_sentences = 15, 3
                    elif child_age == 2:
                        min_words, min_sentences = 20, 3
                    elif _quality.prompts_v5_enabled() and child_age in _quality.AGE_MIN_PAGE_WORDS:
                        min_words, min_sentences = _quality.AGE_MIN_PAGE_WORDS[child_age]
                    else:
                        # Ages 3-12 should not pass as thin caption-like pages.
                        # Keep this below the 115-word writing target so normal
                        # model variance does not cause unnecessary retries.
                        min_words, min_sentences = 90, 4

            if request is not None and self._is_folk_adventure_request(request):
                child_age = self._safe_child_age(request.age)
                if child_age <= 4:
                    min_words, min_sentences = 45, 3
                elif child_age <= 6:
                    min_words, min_sentences = 60, 4
                elif child_age <= 8:
                    min_words, min_sentences = 80, 4
                elif child_age <= 10:
                    min_words, min_sentences = 90, 4
                else:
                    min_words, min_sentences = 95, 4

            canon_shape_ok = True
            if request is not None and self._is_canon_request(request):
                # Canon Story Worlds must remain economical for read-aloud and
                # Parent Voice. This is deliberately Canon-only; Bedtime Stories
                # retain their existing validation and seven-page architecture.
                canon_max_units = 520 if base_language == "ja" else 165
                canon_shape_ok = (
                    word_count <= canon_max_units
                    and sentence_count <= 9
                    and 1 <= paragraph_count <= 2
                )
                if not canon_shape_ok:
                    print(
                        f"[PERF] canon_page_shape_rejected index={index} "
                        f"units={word_count}/{canon_max_units} "
                        f"sentences={sentence_count}/9 paragraphs={paragraph_count}/2"
                    )

            bedtime_shape_ok = True
            if (
                request is not None
                and not self._is_canon_request(request)
                and not self._is_folk_adventure_request(request)
            ):
                page_number = (start_page_number or 2) + index - 1
                budget = self._standard_bedtime_page_budget(
                    request.age,
                    page_number,
                    request.storyLanguageCode,
                )
                hard_max = budget.get("hard_max")
                if hard_max is not None and word_count > hard_max:
                    bedtime_shape_ok = False
                    print(
                        f"[PERF] bedtime_page_length_rejected page={page_number} "
                        f"words={word_count} hard_max={hard_max}"
                    )

            early_end_ok = True
            if keep_order and request is not None:
                page_number = (start_page_number or 2) + index - 1
                raw_text = raw_pages[index - 1] if index <= len(raw_pages) else text
                if page_number < self._intended_page_count(request) and re.search(r"\bThe End\b[.!]?\s*$", raw_text.strip(), re.IGNORECASE):
                    early_end_ok = False
                    print(f"[PERF] bedtime_early_the_end_rejected page={page_number}")

            if (
                word_count >= min_words
                and sentence_count >= min_sentences
                and canon_shape_ok
                and bedtime_shape_ok
                and early_end_ok
            ):
                valid_pages.append(text)
            else:
                print(
                    f"[PERF] generated_page_rejected index={index} "
                    f"words={word_count} sentences={sentence_count} "
                    f"paragraphs={paragraph_count}"
                )
                if keep_order:
                    break
        return valid_pages

    @staticmethod
    def _normalise_boundary_overlap_text(text: str) -> str:
        """Normalise story text only for exact page-boundary overlap comparison."""
        cleaned = str(text or "").strip().casefold()
        cleaned = (
            cleaned
            .replace("“", '"').replace("”", '"').replace("„", '"')
            .replace("«", '"').replace("»", '"')
            .replace("’", "'").replace("‘", "'")
            .replace("–", "-").replace("—", "-")
        )
        cleaned = re.sub(r"\s+", " ", cleaned)
        return cleaned.strip()

    @staticmethod
    def _story_sentence_spans(text: str) -> list[tuple[int, int, str]]:
        """Return multilingual sentence spans while preserving source offsets."""
        source = str(text or "")
        if not source.strip():
            return []
        spans: list[tuple[int, int, str]] = []
        pattern = re.compile(r'.+?(?:[.!?؟。！？]+(?:["”’»\)]*)|$)', flags=re.DOTALL)
        for match in pattern.finditer(source):
            sentence = match.group(0).strip()
            if sentence:
                spans.append((match.start(), match.end(), sentence))
        return spans

    def _remove_page_boundary_duplicate(
        self,
        previous_page: str,
        new_page: str,
        language_code: Optional[str] = "en",
    ) -> tuple[str, bool, str]:
        """Remove only a confirmed repeated prefix copied from the prior page."""
        previous = self._sanitize_generated_page_text(previous_page)
        candidate = self._sanitize_generated_page_text(new_page)
        if not previous or not candidate:
            return candidate, False, "empty_boundary"

        prev_spans = self._story_sentence_spans(previous)
        new_spans = self._story_sentence_spans(candidate)
        if not prev_spans or not new_spans:
            return candidate, False, "no_sentence_spans"

        max_sentences = min(4, len(prev_spans), len(new_spans))
        for count in range(max_sentences, 0, -1):
            prev_chunk = " ".join(span[2] for span in prev_spans[-count:])
            new_chunk = " ".join(span[2] for span in new_spans[:count])
            prev_norm = self._normalise_boundary_overlap_text(prev_chunk)
            new_norm = self._normalise_boundary_overlap_text(new_chunk)
            if not prev_norm or prev_norm != new_norm:
                continue

            base_lang = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
            if base_lang == "ja":
                substantial = len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff々〆ヵヶA-Za-z0-9]', new_norm)) >= 20
            else:
                substantial = len(new_norm.split()) >= 8
            if not substantial:
                continue

            cut_at = new_spans[count - 1][1]
            cleaned = self._sanitize_generated_page_text(candidate[cut_at:].lstrip(" \t\r\n"))
            if not cleaned:
                return candidate, False, "overlap_would_empty_page"
            return cleaned, True, f"exact_{count}_sentence_boundary_overlap"

        prev_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", previous) if p.strip()]
        new_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", candidate) if p.strip()]
        if prev_paragraphs and new_paragraphs:
            prev_norm = self._normalise_boundary_overlap_text(prev_paragraphs[-1])
            new_norm = self._normalise_boundary_overlap_text(new_paragraphs[0])
            if prev_norm and prev_norm == new_norm:
                base_lang = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
                substantial = (
                    len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff々〆ヵヶA-Za-z0-9]', new_norm)) >= 20
                    if base_lang == "ja"
                    else len(new_norm.split()) >= 8
                )
                if substantial and len(new_paragraphs) > 1:
                    cleaned = self._sanitize_generated_page_text("\n\n".join(new_paragraphs[1:]))
                    if cleaned:
                        return cleaned, True, "exact_paragraph_boundary_overlap"

        return candidate, False, "no_exact_boundary_overlap"

    def _ending_text_without_marker(self, text: str) -> str:
        return re.sub(r"\s*The End\.\s*$", "", str(text or "").strip(), flags=re.IGNORECASE).strip()

    def _ensure_the_end(self, text: str) -> str:
        """Guarantee the final stored page ends with the exact closing marker."""
        body = self._ending_text_without_marker(text)
        if not body:
            return "The End."
        return f"{body}\n\nThe End."

    def _sentence_fingerprints(self, text: str) -> set[str]:
        fingerprints: set[str] = set()
        for sentence in re.split(r'(?<=[.!?])\s+', str(text or "")):
            normalized = re.sub(r"[^a-z0-9 ]+", "", sentence.lower())
            normalized = re.sub(r"\s+", " ", normalized).strip()
            if len(normalized.split()) >= 5:
                fingerprints.add(normalized)
        return fingerprints

    def _validate_final_page(
        self,
        page: str,
        existing_pages: list[str],
        language_code: Optional[str] = "en",
        request: Optional[GenerateStoryRequest] = None,
    ) -> tuple[bool, str]:
        """Reject obvious mid-story, repeated, or open-ended final pages.

        Japanese does not delimit words with spaces, so the historical 45-word
        check must use the existing language-safe story-unit counter instead.
        Standard Bedtime ages 0-2 use their existing age-aware final-page floor
        so toddler endings are not rejected for being appropriately short.
        """
        body = self._ending_text_without_marker(page)
        language = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        content_units = self._story_text_units(body, language)
        minimum_units = 80 if language == "ja" else 45
        if (
            request is not None
            and language != "ja"
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
            and self._safe_child_age(request.age) <= 2
        ):
            # Ages 0-2 already use lower continuation validation floors because
            # their pages are intentionally very short. The final-page validator
            # must use the same acceptance floor rather than the writing target
            # minimum, otherwise a valid toddler ending can be rejected solely
            # for being shorter than the preferred target range.
            child_age = self._safe_child_age(request.age)
            minimum_units = 10 if child_age == 0 else 15 if child_age == 1 else 20
        if content_units < minimum_units:
            return False, "final_page_too_short"
        if self._count_story_sentences(body) < 3:
            return False, "final_page_too_few_sentences"
        if body.rstrip().endswith(("?", "？", "؟")):
            return False, "final_page_ends_with_question"

        lower = body.lower()

        # Reject common AI-style emotional summaries so the focused final-page
        # retry produces a concrete story-specific closing image or callback.
        final_sentences = [
            part.strip()
            for part in re.split(r'(?<=[.!?])\s+', body)
            if part.strip()
        ]
        final_sentence = final_sentences[-1].lower() if final_sentences else ""
        generic_final_patterns = (
            "felt like the bravest",
            "felt very brave",
            "felt so brave",
            "felt very proud",
            "felt so proud",
            "was very proud",
            "was the bravest",
            "was ready for anything",
            "could do anything",
            "would never forget",
            "had learned",
            "realised that",
            "realized that",
            "understood that",
        )
        if any(pattern in final_sentence for pattern in generic_final_patterns):
            return False, "final_sentence_is_generic_emotional_summary"

        unfinished_patterns = (
            "now for ",
            "what would happen next",
            "what happened next",
            "to be continued",
            "this was only the beginning",
            "the adventure was just beginning",
            "another adventure waited",
            "another adventure was waiting",
            "couldn't wait for the next",
            "could not wait for the next",
            "a new mystery",
            "a new clue",
        )
        if any(pattern in lower[-260:] for pattern in unfinished_patterns):
            return False, "final_page_contains_continuation_hook"

        previous_fingerprints: set[str] = set()
        for previous_page in existing_pages:
            previous_fingerprints.update(self._sentence_fingerprints(previous_page))
        final_fingerprints = self._sentence_fingerprints(body)
        if final_fingerprints:
            overlap = len(final_fingerprints & previous_fingerprints) / len(final_fingerprints)
            if overlap >= 0.45:
                return False, f"final_page_repeats_previous_content_{overlap:.2f}"

        return True, "ok"

    def _canon_exact_sentence_duplicate_reason(
        self,
        page: str,
        language_code: Optional[str] = "en",
    ) -> Optional[str]:
        """Reject substantial exact sentence duplication inside one Canon page."""
        seen: set[str] = set()
        base_lang = str(language_code or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        for _, _, sentence in self._story_sentence_spans(page):
            normalized = self._normalise_boundary_overlap_text(sentence)
            if not normalized:
                continue
            substantial = (
                len(re.findall(r'[\u3040-\u30ff\u3400-\u9fff々〆ヵヶA-Za-z0-9]', normalized)) >= 20
                if base_lang == "ja"
                else len(normalized.split()) >= 6
            )
            if not substantial:
                continue
            if normalized in seen:
                return "canon_exact_sentence_repeated_within_page"
            seen.add(normalized)
        return None

    def _canon_minimum_narrative_pages(self, request: GenerateStoryRequest) -> int:
        """Return a Canon-only minimum breadth floor derived from protected events.

        This is not a fixed final page count. It prevents a multi-event folklore
        source being collapsed into a synopsis-sized telling before the normal
        progression reviewer has had room to develop the protected sequence.
        Short Canon records may still finish in four pages; denser records get a
        proportionally wider floor, capped well below the abnormal 12-page guard.
        """
        if not self._is_canon_request(request):
            return 0

        contract = self._canon_contract(request)
        events = contract.get("required_events") or []
        if not isinstance(events, list):
            return 4

        event_count = len([event for event in events if str(event).strip()])
        if event_count <= 0:
            return 4

        # Page 1 is already constrained to the first required event. Thereafter,
        # roughly two consecutive protected events per page is a reasonable
        # maximum narrative density for a readable scene-led retelling. Very
        # large source records are capped so this remains a minimum breadth
        # floor, never an instruction to generate an excessively long story.
        derived_floor = (event_count + 2) // 2  # ceil((event_count + 1) / 2)
        return max(4, min(8, derived_floor))

    async def _review_canon_continuation_progression(
        self,
        request: GenerateStoryRequest,
        title: str,
        existing_pages: list[str],
        candidate_page: str,
    ) -> tuple[bool, str, list[str]]:
        """Reject Canon continuations that retell covered material instead of advancing."""
        if not self.model:
            return True, "review_skipped_no_model", []

        contract = self._canon_contract(request)
        existing_text = "\n\n".join(
            f"Page {index + 1}: {page}" for index, page in enumerate(existing_pages)
        )
        candidate_number = len(existing_pages) + 1
        minimum_narrative_pages = self._canon_minimum_narrative_pages(request)
        prompt = f"""Review one proposed continuation page of a canonical folklore retelling.
Return only JSON matching the supplied schema. Use the Canon record as the authority.
This is a progression review, not a writing review: determine whether the proposed new page genuinely advances the protected Canon instead of retelling material already covered.

EXACT STORY TITLE:
{title}

CANON RECORD:
{json.dumps(contract, ensure_ascii=False, separators=(',', ':'))}

ALREADY PUBLISHED PAGES:
{existing_text}

PROPOSED PAGE {candidate_number}:
{candidate_page}

REVIEW RULES:
- advances_canon: true only if the proposed page completes an unfinished required event or tells at least one genuinely new consecutive required event. More description of an already-complete event is not advancement.
- next_required_event_respected: compare ALREADY PUBLISHED PAGES with required_events from the beginning. Identify the earliest event absent or only partly told. The proposed page must continue that obligation before moving later.
- no_completed_event_repeated: false if the proposed page re-narrates, paraphrases, or stages again a required event already complete in the published pages, except for a very brief necessary callback that immediately advances to new material.
- no_semantic_recap: false if a substantial part of the proposed page merely re-explains an already-known action, conflict, consequence, landscape explanation, motivation, or ending in new wording.
- required_event_order_preserved: no protected event is moved earlier/later, skipped, merged away, or retrospectively implied.
- no_invented_canon: no new cause, action, helper, object, motive, resolution, or folklore explanation is introduced beyond the protected record and allowed embellishments.
- narrative_pacing_preserved: the protected sequence is told as readable scenes rather than compressed into a synopsis. The Canon-only minimum narrative breadth for this source is {minimum_narrative_pages} pages. If proposed Page {candidate_number} is BEFORE that floor, return false when this page rushes through so many consecutive required events that the remaining Canon would be exhausted, or nearly exhausted, before Page {minimum_narrative_pages}. Brief directly-connected events may share a page, but defining actions and consequences need enough narrative space to be understood on first read-aloud.
- A proposed ending is allowed only when every required event and the required ending are genuinely complete AND the minimum narrative breadth has been reached.
- required_changes: when rejecting, state precisely which already-covered event must NOT be repeated, which earliest unfinished required event must be told next, and when relevant which later events must be left for subsequent pages instead of being compressed into this one.
"""
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._gen("canon_review", request),
                    prompt,
                    self._canon_continuation_review_response_schema(),
                    1200,
                ),
                timeout=BACKGROUND_PAGE_TIMEOUT_SECONDS,
            )
            response_text = getattr(response, "text", None)
            if not response_text or not isinstance(response_text, str):
                return False, "canon_progression_review_empty_response", [
                    "Continue from the earliest unfinished required Canon event without retelling completed events."
                ]
            result = self._clean_json_response(response_text)
            checks = (
                "advances_canon",
                "next_required_event_respected",
                "no_completed_event_repeated",
                "no_semantic_recap",
                "required_event_order_preserved",
                "no_invented_canon",
                "narrative_pacing_preserved",
            )
            failed = [key for key in checks if result.get(key) is not True]
            required_changes = [
                str(item).strip()
                for item in (result.get("required_changes") or [])
                if str(item).strip()
            ][:6]
            if failed:
                if not required_changes:
                    required_changes = [
                        "Do not retell any required event already complete in the published pages.",
                        "Continue from the earliest required Canon event that is absent or only partly told.",
                        "Advance the Canon in recorded order and stop once the new event material for this page is complete.",
                    ]
                reason = str(result.get("reason") or "").strip()
                return False, f"canon_progression_review_failed:{','.join(failed)}:{reason}"[:700], required_changes
            return True, "ok", []
        except Exception as exc:
            # Progression assurance is Canon-specific. Fail closed for this
            # candidate so a transient reviewer failure cannot publish a known
            # repetition-prone continuation unchecked.
            print(f"[PERF] canon_continuation_progression_review_unavailable error={str(exc)[:300]}")
            return False, "canon_progression_review_unavailable", [
                "Regenerate the same next Canon page and continue from the earliest unfinished required event."
            ]

    async def _review_canon_final_page_semantics(
        self,
        request: GenerateStoryRequest,
        title: str,
        existing_pages: list[str],
        candidate_page: str,
    ) -> tuple[bool, str, list[str], dict[str, bool]]:
        """Verify that a candidate Canon ending completes the recorded folklore."""
        if not self.model:
            return True, "review_skipped_no_model", [], {}

        contract = self._canon_contract(request)
        story_text = "\n\n".join(
            f"Page {index + 1}: {page}"
            for index, page in enumerate([*existing_pages, candidate_page])
        )
        prompt = f"""Review the final page of a canonical children's folklore retelling.
Return only JSON matching the supplied schema. Use the Canon record as the authority.
Reject an ending that is grammatically finished but does not complete the defining folklore ending.
A Canon story is NOT complete merely because its final event is present: verify the FULL generated story against EVERY item in required_events before allowing completion.
Do not infer that an earlier required event happened merely because a later event or ending makes sense. It must be present in substance in the generated prose.
Do not apply normal PillowTales requirements for a child-led solution, parent theme, or selected moral.

EXACT STORY TITLE:
{title}

CANON RECORD:
{json.dumps(contract, ensure_ascii=False, separators=(',', ':'))}

FULL GENERATED STORY:
{story_text}

REVIEW RULES:
- canonical_ending_complete: the defining ending in ending_rules and required events is fully shown, not summarised away or stopped early.
- all_required_events_present: inspect EVERY ordered item in CANON RECORD.required_events one by one against the FULL GENERATED STORY. Return true only when every required event is actually told in substance. A later consequence, summary, implication, or valid ending does not count as evidence that an omitted earlier event happened.
- required_final_events_present: all events needed to complete the recorded ending appear in substance.
- required_event_order_preserved: every required event that appears remains in the protected recorded order; no event is moved, merged away, substituted or retrospectively implied.
- canonical_characters_preserved: legendary characters keep their identities, roles, motivations, and outcomes.
- audience_fidelity_preserved: apply the selected Story Worlds audience. For 16_plus, any difficult protected required event such as a killing, death, betrayal, punishment, cannibalism, frightening supernatural act or other defining consequence must be stated plainly enough that the event and its causal meaning remain clear. It may be non-graphic, but it must not be euphemised into vague harm, sadness or wrongdoing. For child/teen audiences, age-safe wording may soften presentation but must still preserve the event itself.
- no_invented_resolution: no new object, helper, villain, quest, moral, or substitute solution resolves the legend.
- child_does_not_change_outcome: the child remains outside the legend and does not enter, observe, accompany, speak to, assist, warn, replace, or alter any canonical character, event, or result.
- no_unfinished_canon_event: no recorded required event remains omitted or pending and there is no sequel hook.
- satisfying_canonical_close: the story ends naturally inside the canonical narrative with no listener frame, parent exchange, epilogue or commentary.
- required_changes: if any required event is missing or over-sanitised, name that event explicitly and instruct the generator to restore it in its correct recorded position. Give 1-6 precise imperative repairs using only the Canon record.
"""
        try:
            response = await asyncio.to_thread(
                self._gen("canon_review", request),
                prompt,
                self._canon_ending_review_response_schema(),
                1600,
            )
            response_text = getattr(response, "text", None)
            if not response_text or not isinstance(response_text, str):
                return False, "canon_semantic_review_empty_response", ["Complete the recorded canonical ending without inventing a replacement resolution."], {}
            result = self._clean_json_response(response_text)
            checks = (
                "canonical_ending_complete",
                "all_required_events_present",
                "required_final_events_present",
                "required_event_order_preserved",
                "canonical_characters_preserved",
                "audience_fidelity_preserved",
                "no_invented_resolution",
                "child_does_not_change_outcome",
                "no_unfinished_canon_event",
                "satisfying_canonical_close",
            )
            check_results = {key: result.get(key) is True for key in checks}
            failed = [key for key, passed in check_results.items() if not passed]
            required_changes = [
                str(item).strip()
                for item in (result.get("required_changes") or [])
                if str(item).strip()
            ][:6]
            if failed:
                if not required_changes:
                    required_changes = [
                        "Restore every missing required Canon event in its recorded order, including any earlier event omitted before the ending.",
                        "For the selected audience, preserve each required event clearly in substance; for 16+ do not euphemise a difficult protected event into vague harm or sadness.",
                        "Remove any invented resolution or child-led change to the outcome and close only after the full Canon sequence and ending are complete.",
                    ]
                reason = str(result.get("reason") or "").strip()
                return False, f"canon_semantic_review_failed:{','.join(failed)}:{reason}"[:700], required_changes, check_results
            return True, "ok", [], check_results
        except Exception as exc:
            # As with the normal reviewer, log loss of semantic assurance rather
            # than fabricating Canon completion locally.
            print(f"[PERF] canon_final_page_semantic_review_unavailable error={str(exc)[:300]}")
            return True, "canon_semantic_review_unavailable", [], {}

    async def _canon_can_finish_on_current_page(
        self,
        request: GenerateStoryRequest,
        title: str,
        pages: list[str],
    ) -> tuple[bool, str]:
        """Allow Canon to finish on whichever page the protected source completes.

        This is background-only and does not change Page-1-first generation.
        The existing Canon semantic reviewer remains the authority.
        """
        # Canon completion requires both semantic completeness and enough
        # narrative breadth for the protected event sequence. The floor is
        # derived from required-event density, not hardcoded per story, and is
        # only a minimum: Canon may continue beyond it whenever events remain.
        # This remains background-only; Page-1-first delivery is unchanged.
        if not self._is_canon_request(request):
            return False, "not_applicable"
        minimum_narrative_pages = self._canon_minimum_narrative_pages(request)
        if len(pages) < minimum_narrative_pages:
            return False, f"canon_minimum_narrative_pages_not_reached:{minimum_narrative_pages}"

        semantic_valid, semantic_reason, _, check_results = await self._review_canon_final_page_semantics(
            request=request,
            title=title,
            existing_pages=pages[:-1],
            candidate_page=pages[-1],
        )
        critical_checks = (
            "canonical_ending_complete",
            "all_required_events_present",
            "required_final_events_present",
            "required_event_order_preserved",
            "canonical_characters_preserved",
            "audience_fidelity_preserved",
            "no_invented_resolution",
            "child_does_not_change_outcome",
            "no_unfinished_canon_event",
            "satisfying_canonical_close",
        )
        critical_pass = bool(check_results) and all(
            check_results.get(key) is True for key in critical_checks
        )
        return bool(semantic_valid and critical_pass), semantic_reason

    async def _review_final_page_semantics(
        self,
        request: GenerateStoryRequest,
        title: str,
        existing_pages: list[str],
        candidate_page: str,
    ) -> tuple[bool, str, list[str], dict[str, bool]]:
        """Review whether Page 7 genuinely completes the story."""
        if not self.model:
            return True, "review_skipped_no_model", [], {}

        # Standard Bedtime ages 0-2 use a deliberately tiny, concrete story
        # structure. The general semantic ending reviewer evaluates richer
        # seven-page storycraft (opening promise, earned callback, causal moral,
        # etc.) and can reject an otherwise correct toddler landing for not
        # behaving like an older-child story. Keep deterministic final-page
        # validation and the age-specific Page-7 prompt, but do not apply the
        # older semantic reviewer to these very-young standard Bedtime stories.
        if (
            not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
            and self._safe_child_age(request.age) <= 2
        ):
            return True, "very_young_bedtime_semantic_review_not_applicable", [], {}

        moral_required = self._moral_requested(request) and not self._is_folk_adventure_request(request)
        story_text = "\n\n".join(
            f"Page {index + 1}: {page}" for index, page in enumerate([*existing_pages, candidate_page])
        )
        spine = self._story_spine_block(request=request, title=title, first_page=(existing_pages or [""])[0])
        moral_rule = (
            "- moral_visible_through_action: the requested moral is demonstrated by a meaningful choice or consequence.\n"
            "- moral_not_explained: the story does NOT name, paraphrase, define, interpret, summarise, or explain the requested moral as a lesson in dialogue, narration, internal thought, reflection, or the final lines. Reject elegant moral commentary too, including lines that explain success by saying a virtue was the secret, key, answer, magic, or thing the protagonist learned."
            if moral_required else
            "- No moral was requested. Do not assess, request or repair a moral."
        )
        mode_rules = (
            """LIVING WORLD ENDING REVIEW:
- Page 6 should contain the decisive action/climax or make the resolution inevitable.
- Page 7 may complete that already-established climax, but it must also provide consequence, relief, callback and safe settling.
- Do NOT demand a new solution if Pages 1-6 already resolved the main problem.
- Reject Page 7 if it invents a new cause, unrelated clue, unestablished solution method, new task, or sequel hook."""
            if self._is_folk_adventure_request(request) else
            """STANDARD BEDTIME STORY ENDING REVIEW:
- Judge this as a complete seven-page children's story, not merely as a locally valid final paragraph.
- Page 7 must answer or fulfil the wish, question, promise, relationship need, or problem introduced on Page 1.
- CLOSE WHAT YOU OPEN: if the story established a meaningful owner, home, recipient, destination, promise, duty to return something, missing person/object, or wider stake, Page 7 must explicitly account for that thread before reward, celebration, or settling. Merely finding or recovering an object is not enough when the story established that it belongs somewhere or to someone. The owner does not need to appear: an established character may return it, restore it to its established place, or clearly confirm the handoff.
- The decisive result must be earned by the child's earlier actions, choices, relationships, clues, habits, or established story rules.
- A generic celebration, generic praise, sudden gift, unexplained magical fix, or interchangeable bedtime paragraph is not a satisfying ending.
- If the ending could be swapped into another story with only names changed, reject it.
- The final callback should come from something established earlier and create recognition rather than summarising the lesson.
- After the decisive action demonstrates the moral, the final settling lines must show concrete story-specific aftermath or sensory callback, not interpret what the protagonist learned or why the solution worked.
- Reject an ending that both demonstrates the moral through action and then explains that same moral in polished or metaphorical language."""
        )
        prompt = f"""Review the ending of this children's bedtime story.
Return only JSON matching the supplied schema. Be demanding about story quality but do not invent extra plot when repairing.

{spine}

FULL STORY INCLUDING CANDIDATE FINAL PAGE:
{story_text}

{mode_rules}

REVIEW RULES:
- resolves_opening_promise: the Page 1 wish, question, promise, relationship need, or problem is genuinely answered or fulfilled by the end.
- resolves_main_problem: the central external problem is actually completed, not merely beginning to complete.
- closes_meaningful_open_threads: every meaningful ownership, return/handoff, recipient/destination, promise, missing person/object, explicit question, relationship need, or wider-stake thread deliberately raised earlier has an outcome. If a recovered object was established as belonging to someone or somewhere, reject the ending when it is only found/held and never returned, restored, handed off, or clearly accounted for.
{moral_rule}
- emotional_payoff_complete: the promised relationship or emotional change is shown through action or dialogue.
- callback_earned: at least one earlier detail returns with purpose.
- no_new_plot: Page 7 adds no new character, task, mystery, object, place, rule, or sequel hook.
- ending_feels_earned: the ending depends on specific events, choices, relationships, clues, habits, or rules from Pages 2-6.
- satisfying_ending: the result feels like the natural destination of Pages 1-6 and includes a brief settled afterglow, not simply a stopped scene.
- required_changes: give 1-6 short imperative repairs using only established material from Pages 1-6.
"""
        if self._v8_applies(request):
            prompt = _v8mod.adjust_review_prompt(prompt)
        try:
            response = await asyncio.to_thread(
                self._gen("planner", request),
                prompt,
                self._ending_review_response_schema(include_moral=moral_required),
                1400,
            )
            response_text = getattr(response, "text", None)
            if not response_text or not isinstance(response_text, str):
                return False, "semantic_review_empty_response", ["Complete the original opening promise and main problem."], {}
            result = self._clean_json_response(response_text)
            checks = [
                "resolves_opening_promise", "resolves_main_problem", "closes_meaningful_open_threads",
                "emotional_payoff_complete", "callback_earned", "no_new_plot", "ending_feels_earned", "satisfying_ending",
            ]
            if moral_required:
                checks.extend(["moral_visible_through_action", "moral_not_explained"])
            check_results = {key: result.get(key) is True for key in checks}
            failed = [key for key, passed in check_results.items() if not passed]
            required_changes = [str(item).strip() for item in (result.get("required_changes") or []) if str(item).strip()][:6]
            if failed:
                reason = str(result.get("reason") or "").strip()
                if not required_changes:
                    required_changes = [
                        "Complete the original opening promise and main problem on Page 7.",
                        "Close every meaningful ownership, return/handoff, promise, missing-object, or wider-stake thread already established.",
                        "Show the emotional result through action or dialogue.",
                        "End with an established story-specific callback and a settled final image.",
                    ]
                return False, f"semantic_review_failed:{','.join(failed)}:{reason}"[:700], required_changes, check_results
            return True, "ok", [], check_results
        except Exception as exc:
            print(f"[PERF] final_page_semantic_review_skipped error={str(exc)[:300]}")
            # Standard Bedtime quality is fail-closed: an unavailable semantic
            # reviewer is not editorial approval. Retry the final page instead.
            # Folk Adventure / Story Worlds behaviour is intentionally unchanged.
            if not self._is_folk_adventure_request(request):
                return False, "semantic_review_unavailable", [
                    "Regenerate Page 7 and complete the original opening promise and main problem.",
                    "Show the consequence and emotional payoff before the calm bedtime landing.",
                ], {}
            return True, "semantic_review_unavailable", [], {}

    def _final_page_repair_block(
        self,
        rejection_reason: Optional[str],
        required_changes: Optional[list[str]],
        repair_attempt: int,
        completion_first: bool = False,
    ) -> str:
        """Build targeted Page 7 repair instructions from the reviewer output."""
        changes = required_changes or [
            "Complete the original opening promise and main problem.",
            "Close every meaningful ownership, return/handoff, promise, missing-object, or wider-stake thread already established.",
            "Show the emotional payoff through action or dialogue.",
            "Use an earlier story detail as the final callback.",
        ]
        change_lines = "\n".join(f"- {item}" for item in changes[:6])
        priority = """
COMPLETION-FIRST FINAL REPAIR:
- This is the last recovery pass. A complete, coherent ending is mandatory.
- Do not stop while an egg is cracking, a door is opening, a character is arriving, or a solution is merely beginning.
- Show the promised outcome fully happening on this page.
- Include the relationship or emotional result promised by Page 1.
- Use only established characters, objects, rules, actions, and locations.
""" if completion_first else ""
        return f"""
TARGETED FINAL PAGE REPAIR — ATTEMPT {repair_attempt}:
The ending reviewer rejected the previous Page 7 for this exact reason:
{rejection_reason or 'The ending did not fully complete the story.'}

REQUIRED CHANGES — APPLY EVERY ONE:
{change_lines}

- Rewrite Page 7 from scratch; do not merely edit its final sentence.
- Resolve the exact promise and problem established by Pages 1-6.
- Before reward, celebration, or settling, explicitly account for every meaningful owner/home/recipient/destination, return duty, promise, missing person/object, or wider stake already established. Finding an owned object is not complete until its return, restoration, handoff, or safe destination is clear. Do not introduce a new character to do this.
- The decisive solution must come from the established protagonist or from consequences already earned in the story.
- Show the completed result, then a brief emotional afterglow, then a safe settled final image.
- Do not introduce a new method, character, object, clue, sound, task, place, or surprise.
- Do not end at the instant something begins to happen. Show what happens and what it means to the existing characters.
- End with one concrete callback from Pages 1-6 followed by exactly: The End.
{priority}
"""


    async def _generate_remaining_pages_batch(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        working_pages: list[str],
        batch_count: int,
        timeout_seconds: Optional[float] = None,
        max_attempts_override: Optional[int] = None,
        lenient_draft: bool = False,
        gen_role: str = "pages",
        force_backup: bool = False,
    ) -> list[str]:
        """Generate and validate a continuation batch.

        lenient_draft (draft-and-revise only): keep a short draft instead of
        rejecting it, cut a draft at a page that fails boundary cleanup, and
        record moral-word pages for rewrite instead of rejecting the batch.

        Standard Bedtime Stories retain their fixed final-page review. Canon
        Story Worlds use ordinary one-page continuation here and are completed
        separately by source-led semantic review in the background loop.
        """
        next_page_number = len(working_pages) + 1
        intended_final_page = self._intended_page_count(request)
        is_final_page_batch = (
            not self._is_canon_request(request)
            and batch_count == 1
            and next_page_number == intended_final_page
        )
        max_attempts = (
            5
            if is_final_page_batch
            else (3 if self._is_canon_request(request) else BACKGROUND_PAGE_MAX_ATTEMPTS)
        )
        if max_attempts_override:
            max_attempts = max(1, int(max_attempts_override))
        page_timeout = float(timeout_seconds or BACKGROUND_PAGE_TIMEOUT_SECONDS)
        last_error: Optional[str] = None
        last_required_changes: list[str] = []
        # Bedtime (1 Dec 2026): after a timeout, retry on the backup model with a longer limit.
        bedtime_slow_retry = self._v8_applies(request)
        use_backup = bool(force_backup and bedtime_slow_retry)
        if bedtime_slow_retry and not use_backup and gen_role != "draft" and _quality.slow_evening(request):
            # Slow evening already seen in this story: skip the slow model for this page.
            use_backup = True
            page_timeout = max(page_timeout, _quality.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS)
            _quality.trace_event(request, "slow_backup", page=next_page_number,
                                 model=_quality.slow_backup_model(), timeout=page_timeout, reason="slow_evening")

        for generation_attempt in range(1, max_attempts + 1):
            prompt = self._build_remaining_pages_prompt(
                request=request,
                companion=companion,
                title=title,
                existing_pages=working_pages,
                remaining_page_count=batch_count,
                next_page_number=next_page_number,
            )
            if not self._is_canon_request(request) and not self._is_folk_adventure_request(request):
                _quality_state = _quality.get_state(request)
                prompt = _quality.inject_before_output_format(
                    prompt,
                    "\n".join(block for block in (
                        _quality.plan_page_focus_block(_quality_state.get("plan"), next_page_number, batch_count),
                        _quality.avoid_repeats_block(request, _quality_state.get("history") or {}, companion),
                    ) if block),
                )
                if generation_attempt > 1:
                    _quality.trace_event(
                        request, "page_retry", page=next_page_number, attempt=generation_attempt,
                        previous_rejection=str(last_error or "")[:200],
                    )
            if generation_attempt > 1 and str(last_error or "").startswith("moral_leak_"):
                prompt += f"""

MORAL LEAK REPAIR — NON-NEGOTIABLE:
- The previous continuation exposed the private moral label {request.moral!r}.
- Rewrite this batch without using that label anywhere.
- Do not substitute a direct synonym or explanatory lesson sentence.
- Let the protagonist's concrete choice and its consequence carry the meaning, then move the plot forward.
"""
            if (
                not self._is_canon_request(request)
                and not self._is_folk_adventure_request(request)
                and generation_attempt > 1
            ):
                budget = self._standard_bedtime_page_budget(
                    request.age,
                    next_page_number,
                    request.storyLanguageCode,
                )
                hard_max = budget.get("hard_max")
                if hard_max is not None:
                    prompt += f"""

STANDARD BEDTIME PAGE-BUDGET REPAIR — ATTEMPT {generation_attempt}:
- The previous Page {next_page_number} candidate was rejected or unusable.
- Rewrite the SAME narrative beat; do not simplify the story, remove its humour, weaken characterisation, or invent new events.
- Preserve the established event, choice, callback, dialogue purpose and emotional purpose, but compress repetition and unnecessary elaboration.
- Target {budget['target_min']}-{budget['target_max']} words. HARD MAXIMUM: {hard_max} words.
- Do not move later-page events forward just to fill space. Leave the remaining story beats for their proper pages.
- Keep natural read-aloud cadence and age-appropriate prose.
"""

            if (
                self._is_canon_request(request)
                and not is_final_page_batch
                and generation_attempt > 1
            ):
                prompt += f"""
CANON CONTINUATION PAGE REPAIR — ATTEMPT {generation_attempt}:
- The previous continuation candidate was rejected: {last_error or 'too thin, repetitive, or incomplete'}.
- Reviewer-required progression repairs: {json.dumps(last_required_changes, ensure_ascii=False)}
- Rewrite Page {next_page_number} as a complete story page.
- Use about 90-140 words, normally 5-7 read-aloud sentences, and exactly 2 short paragraphs.
- Keep the page under 160 words.
- Tell the protected Canon material clearly and economically.
- If one required event is naturally complete before the page is full, continue into the next consecutive required event rather than stretching the first event with extra description.
- Do not add filler dialogue, reactions or atmosphere solely to increase length.
- Do not advance merely to add length, and do not skip or reorder required events.
- Do not recap Page {next_page_number - 1}.
- Return only the required JSON.
"""

            if is_final_page_batch and generation_attempt > 1:
                if self._is_canon_request(request):
                    prompt += f"""
CANON FINAL PAGE REPAIR — ATTEMPT {generation_attempt}:
- The previous page failed Canon completeness review: {last_error or 'unknown failure'}.
- Required repairs from the reviewer: {json.dumps(last_required_changes, ensure_ascii=False)}
- Rewrite the final page from scratch using only the protected Canon record and events already established in Pages 1-6.
- Explicitly complete every reviewer-listed missing Canon event in the recorded order.
- Do not repeat already-completed earlier events simply to fill space.
- Do not invent a new resolution, moral, object, helper, callback, or child-led solution.
- If several protected closing events remain, use concise scene transitions so they ALL fit naturally on this final page.
- Fully reach the protected required ending, add no listener frame, parent exchange, epilogue or commentary, and end exactly with The End.
"""
                else:
                    prompt += self._final_page_repair_block(
                        rejection_reason=last_error,
                        required_changes=last_required_changes,
                        repair_attempt=generation_attempt,
                        completion_first=(generation_attempt == max_attempts),
                    )

            print(
                f"[PERF] remaining_pages_batch prompt chars={len(prompt)} "
                f"next_page={next_page_number} count={batch_count} attempt={generation_attempt}"
            )

            t_gemini = time.time()
            backup_token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model()) if use_backup else None
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._gen(gen_role, request),
                        prompt,
                        self._story_response_schema(batch_count, include_title=False),
                    ),
                    timeout=page_timeout,
                )
            except asyncio.TimeoutError:
                elapsed = time.time() - t_gemini
                last_error = (
                    f"Gemini continuation timed out after "
                    f"{page_timeout:.0f}s on Page {next_page_number}"
                )
                last_required_changes = []
                print(
                    f"[PERF] remaining_pages_batch TIMEOUT after={elapsed:.2f}s "
                    f"next_page={next_page_number} count={batch_count} "
                    f"attempt={generation_attempt}/{max_attempts}"
                )
                if bedtime_slow_retry and not use_backup:
                    if gen_role != "draft":
                        _quality.mark_slow_evening(request, f"page{next_page_number}")
                    use_backup = True
                    page_timeout = max(page_timeout, _quality.BEDTIME_SLOW_RETRY_TIMEOUT_SECONDS)
                    _quality.trace_event(request, "slow_backup", page=next_page_number,
                                         model=_quality.slow_backup_model(), timeout=page_timeout)
                    print(f"[PERF] remaining_pages_batch SLOW_BACKUP next_page={next_page_number} "
                          f"model={_quality.slow_backup_model()} timeout={page_timeout:.0f}s")
                continue
            finally:
                if backup_token is not None:
                    _quality.SLOW_BACKUP_MODEL_CTX.reset(backup_token)

            print(
                f"[PERF] remaining_pages_batch Gemini took {time.time() - t_gemini:.2f}s "
                f"next_page={next_page_number} count={batch_count} attempt={generation_attempt}"
            )

            response_text = getattr(response, 'text', None)
            if not response_text or not isinstance(response_text, str):
                last_error = "empty response text"
                last_required_changes = [f"Return one complete Page {next_page_number} as valid JSON."]
                continue

            try:
                story_data = self._clean_json_response(response_text)
                if not isinstance(story_data, dict) or 'pages' not in story_data:
                    raise ValueError("Invalid remaining-pages batch format returned by AI")
                batch_pages = self._valid_generated_pages(story_data.get('pages', []), batch_count, request=request, start_page_number=next_page_number,
                                                          keep_order=bool(lenient_draft))
            except Exception as parse_exc:
                print(
                    f"[PERF] remaining_pages_batch parse failed "
                    f"next_page={next_page_number} count={batch_count} "
                    f"attempt={generation_attempt}: {parse_exc}"
                )
                salvaged_pages = self._salvage_pages_from_response_text(response_text, batch_count)
                # Salvaged continuation pages must pass the same validation as
                # normally parsed pages before they can be published. This is
                # especially important for the Spanish standard-Bedtime
                # dialogue-attribution guard in _valid_generated_pages().
                batch_pages = self._valid_generated_pages(
                    salvaged_pages,
                    batch_count,
                    request=request,
                    start_page_number=next_page_number,
                    keep_order=bool(lenient_draft),
                )

            if len(batch_pages) < batch_count and not (lenient_draft and batch_pages):
                last_error = (
                    f"Remaining generation produced only {len(batch_pages)} "
                    f"of {batch_count} pages in batch"
                )
                last_required_changes = ["Return one complete final page with 5-7 sentences in natural read-aloud paragraphs; do not split dialogue from its attribution or attached reaction."]
                continue

            sanitized = self._sanitize_generated_pages(batch_pages[:batch_count])

            # Deterministic page-boundary de-duplication.
            # Remove only exact confirmed overlap copied from the end of the
            # previous page into the start of the new page.
            boundary_cleaned: list[str] = []
            previous_for_boundary = working_pages[-1] if working_pages else ""
            boundary_rejected = False
            for offset, candidate_page in enumerate(sanitized):
                # Surgical Spanish Bedtime safeguard:
                # the generic sentence-boundary de-duplication can split
                # Spanish dialogue at the closing guillemet before a comma
                # attribution (for example: «¿Y ahora qué?», pensó...), then
                # remove only the quoted portion as a false boundary overlap.
                #
                # Bypass that mutating de-duplication ONLY for standard
                # Spanish Bedtime Stories. English, other Bedtime languages,
                # Canon Story Worlds, and Folk Adventures keep the existing
                # behaviour unchanged.
                base_language = (
                    str(request.storyLanguageCode or "en")
                    .strip()
                    .lower()
                    .replace("_", "-")
                    .split("-", 1)[0]
                )
                spanish_standard_bedtime = (
                    base_language == "es"
                    and not self._is_canon_request(request)
                    and not self._is_folk_adventure_request(request)
                )
                if spanish_standard_bedtime:
                    cleaned_page = candidate_page
                    changed = False
                    overlap_reason = "spanish_bedtime_boundary_dedupe_bypassed"
                else:
                    cleaned_page, changed, overlap_reason = self._remove_page_boundary_duplicate(
                        previous_for_boundary,
                        candidate_page,
                        request.storyLanguageCode,
                    )
                page_number = next_page_number + offset

                if changed:
                    print(
                        f"[PERF] page_boundary_duplicate_removed "
                        f"page={page_number} reason={overlap_reason}"
                    )
                    revalidated = self._valid_generated_pages(
                        [cleaned_page],
                        1,
                        request=request,
                        start_page_number=page_number,
                    )
                    if len(revalidated) != 1:
                        last_error = (
                            f"Page {page_number} became too thin after removing "
                            f"repeated content from Page {page_number - 1}"
                        )
                        last_required_changes = [
                            f"Write Page {page_number} with new story content only.",
                            f"Do not repeat or recap Page {page_number - 1}.",
                        ]
                        print(
                            f"[PERF] page_boundary_duplicate_rejected_after_cleanup "
                            f"page={page_number} reason={overlap_reason}"
                        )
                        boundary_rejected = True
                        break
                    cleaned_page = revalidated[0]

                boundary_cleaned.append(cleaned_page)
                previous_for_boundary = cleaned_page

            if boundary_rejected and not (lenient_draft and boundary_cleaned):
                continue

            sanitized = boundary_cleaned

            moral_leak = self._standard_bedtime_moral_leak_reason(
                request,
                pages=sanitized,
            )
            if moral_leak and lenient_draft:
                _quality.get_state(request)["draft_moral_leaks"] = [
                    next_page_number + i for i, page in enumerate(sanitized)
                    if self._standard_bedtime_moral_leak_reason(request, pages=[page])
                ]
                moral_leak = None
            if moral_leak:
                last_error = moral_leak
                last_required_changes = [
                    f"Rewrite without using the selected moral label {request.moral!r}.",
                    "Show the idea only through concrete choice and consequence; do not explain the lesson.",
                ]
                print(
                    f"[PERF] bedtime_moral_leak_rejected "
                    f"page={next_page_number} attempt={generation_attempt} reason={moral_leak}"
                )
                continue

            if self._is_canon_request(request):
                # Canon-only progression gate. Prompt instructions alone are not
                # sufficient: reject exact within-page duplication and semantic
                # re-telling of already-completed Canon before publishing it.
                progression_rejected = False
                review_existing_pages = list(working_pages)
                for offset, candidate_page in enumerate(sanitized):
                    page_number = next_page_number + offset
                    duplicate_reason = self._canon_exact_sentence_duplicate_reason(
                        candidate_page,
                        request.storyLanguageCode,
                    )
                    if duplicate_reason:
                        last_error = duplicate_reason
                        last_required_changes = [
                            f"Rewrite Page {page_number} without repeating any sentence within the page.",
                            "Continue from the earliest unfinished required Canon event instead of adding repeated explanation.",
                        ]
                        print(
                            f"[PERF] canon_continuation_exact_duplicate_rejected "
                            f"page={page_number} reason={duplicate_reason}"
                        )
                        progression_rejected = True
                        break

                    progression_valid, progression_reason, progression_changes = await self._review_canon_continuation_progression(
                        request=request,
                        title=title,
                        existing_pages=review_existing_pages,
                        candidate_page=candidate_page,
                    )
                    if not progression_valid:
                        last_error = progression_reason
                        last_required_changes = progression_changes
                        print(
                            f"[PERF] canon_continuation_progression_rejected "
                            f"page={page_number} reason={progression_reason[:300]!r} "
                            f"required_changes={progression_changes}"
                        )
                        progression_rejected = True
                        break
                    review_existing_pages.append(candidate_page)

                if progression_rejected:
                    continue

            if is_final_page_batch:
                is_canon = self._is_canon_request(request)
                valid, reason = self._validate_final_page(
                    sanitized[0],
                    working_pages,
                    request.storyLanguageCode,
                    request=request,
                )
                repetition_only = reason.startswith("final_page_repeats_previous_content_")
                if not valid and not (is_canon and repetition_only):
                    last_error = reason
                    last_required_changes = [
                        "Write a complete final page rather than a caption or repeated scene.",
                        "Finish the original problem and end without a question or sequel hook.",
                    ]
                    print(
                        f"[PERF] final_page_rejected attempt={generation_attempt} "
                        f"story_title={title!r} reason={reason}"
                    )
                    continue

                if is_canon and repetition_only:
                    # Canon closings can legitimately mention the immediately
                    # preceding defining event, so do not let the generic local
                    # overlap gate prevent the Canon semantic reviewer from
                    # inspecting the complete story. A repeated candidate is
                    # still rejected below unless the semantic review passes and
                    # the page is sufficiently distinct to serve as a closing.
                    last_error = reason
                    print(
                        f"[PERF] canon_final_page_repetition_sent_to_semantic_review "
                        f"attempt={generation_attempt} story_title={title!r} reason={reason}"
                    )

                if is_canon:
                    semantic_valid, semantic_reason, required_changes, check_results = await self._review_canon_final_page_semantics(
                        request=request,
                        title=title,
                        existing_pages=working_pages,
                        candidate_page=sanitized[0],
                    )
                else:
                    semantic_valid, semantic_reason, required_changes, check_results = await self._review_final_page_semantics(
                        request=request,
                        title=title,
                        existing_pages=working_pages,
                        candidate_page=sanitized[0],
                    )
                if not is_canon and not self._is_folk_adventure_request(request):
                    _quality.trace_event(
                        request, "page7_review", attempt=generation_attempt,
                        valid=bool(semantic_valid), reason=str(semantic_reason)[:200],
                        failed=[key for key, passed in (check_results or {}).items() if not passed],
                    )
                if not semantic_valid:
                    last_error = semantic_reason
                    last_required_changes = required_changes
                    print(
                        f"[PERF] final_page_semantic_rejected attempt={generation_attempt} "
                        f"story_title={title!r} reason={semantic_reason} "
                        f"required_changes={required_changes}"
                    )

                    # On the final completion-first pass, accept only when the
                    # essential completion criteria pass. Secondary polish may
                    # never strand a child at six pages.
                    critical_checks = (
                        (
                            "canonical_ending_complete",
                            "all_required_events_present",
                            "required_final_events_present",
                            "audience_fidelity_preserved",
                            "no_invented_resolution",
                            "child_does_not_change_outcome",
                            "no_unfinished_canon_event",
                        )
                        if self._is_canon_request(request)
                        else (
                            "resolves_opening_promise",
                            "resolves_main_problem",
                            "closes_meaningful_open_threads",
                            "emotional_payoff_complete",
                            "no_new_plot",
                            "satisfying_ending",
                        )
                    )
                    critical_pass = bool(check_results) and all(
                        check_results.get(key) is True for key in critical_checks
                    )
                    # Standard Bedtime completion guarantee:
                    # after four semantic-repair attempts, the fifth attempt is
                    # already generated with COMPLETION-FIRST instructions and
                    # has passed all deterministic final-page validation above.
                    # A model-based semantic reviewer must not permanently strand
                    # an otherwise usable Bedtime Story at 6/7. Keep Canon strict.
                    if generation_attempt < max_attempts:
                        continue
                    if self._is_canon_request(request) and not critical_pass:
                        continue
                    if (
                        not self._is_canon_request(request)
                        and not self._is_folk_adventure_request(request)
                        and not critical_pass
                    ):
                        # Completion guarantee for Standard Bedtime: this is the
                        # final completion-first attempt and the candidate has
                        # already passed deterministic final-page validation. A
                        # model reviewer may keep flagging subjective semantic
                        # criteria, but it must never strand the child at 6/7.
                        # Publish this structurally complete Page 7 with an
                        # explicit warning in logs. Canon remains fail-closed.
                        print(
                            f"[PERF] standard_bedtime_final_page_forced_completion "
                            f"story_title={title!r} reason={semantic_reason!r} "
                            f"checks={check_results}"
                        )
                        _quality.trace_set(request, "page7_forced_completion", True)
                    if not self._is_canon_request(request) and not self._is_folk_adventure_request(request):
                        _quality.trace_set(request, "page7_accepted_with_failed_review", True)
                    if self._is_canon_request(request):
                        print(
                            f"[PERF] final_page_completion_validated_with_secondary_warnings "
                            f"story_title={title!r} checks={check_results}"
                        )
                    elif not self._is_folk_adventure_request(request):
                        print(
                            f"[PERF] standard_bedtime_final_page_completion_validated_with_secondary_warnings "
                            f"story_title={title!r} reason={semantic_reason!r} "
                            f"checks={check_results}"
                        )
                    else:
                        # Preserve the existing Living World / Folk Adventure
                        # final-page fallback semantics.
                        print(
                            f"[PERF] standard_bedtime_final_page_completion_fallback "
                            f"story_title={title!r} reason={semantic_reason!r} "
                            f"checks={check_results}"
                        )

                if is_canon and repetition_only:
                    # Even if the full Canon story is semantically complete, do
                    # not publish a Page 7 that is substantially a duplicate of
                    # Page 6. Keep trying for a distinct aftermath/bedtime close.
                    last_required_changes = [
                        "Do not retell or paraphrase Page 6.",
                        "Begin after the last completed canonical event.",
                        "Complete only any remaining canonical aftermath, then return briefly to the external bedtime frame.",
                    ]
                    print(
                        f"[PERF] canon_final_page_repetition_rejected_after_semantic_review "
                        f"attempt={generation_attempt} story_title={title!r} reason={reason}"
                    )
                    continue

                sanitized[0] = self._ensure_the_end(sanitized[0])
                print(
                    f"[PERF] final_page_accepted attempt={generation_attempt} "
                    f"story_title={title!r}"
                )

            if not self._is_canon_request(request) and not self._is_folk_adventure_request(request):
                sanitized = self._freshen_continuation_names(request, sanitized, working_pages, companion)
            return sanitized

        if is_final_page_batch and self._is_canon_request(request):
            # Do not manufacture a meta-story Page 7. If Canon was already
            # complete on Page 6, complete_story_background now detects that
            # before Page 7 is requested. If genuine Canon still remained and
            # all Page 7 attempts failed, preserve the partial story for retry
            # rather than publishing commentary such as "the tale was complete".
            print(
                f"[PERF] canon_final_page_no_meta_fallback story_title={title!r} "
                f"previous_error={last_error!r}"
            )

        raise ValueError(
            f"Remaining generation failed after {max_attempts} attempt(s): "
            f"{last_error or 'unknown error'}"
        )

    def _publish_partial_story_pages(
        self,
        story_id: str,
        user_id: str,
        working_pages: list[str],
        expected_pages: int,
        generation_error: Optional[str] = None,
    ) -> None:
        """Persist currently usable pages without marking the story failed."""
        partial_text = '\n\n'.join(working_pages)
        t_partial_update = time.time()
        print(
            f"[PERF] story_update_partial START story_id={story_id} "
            f"pages={len(working_pages)}/{expected_pages}"
        )
        _PAGE_SHOWN_LOG.setdefault(story_id, {}).setdefault(len(working_pages), time.time())
        if len(_PAGE_SHOWN_LOG) > 300:
            _PAGE_SHOWN_LOG.pop(next(iter(_PAGE_SHOWN_LOG)), None)
        payload = {
            'pages': working_pages,
            'full_text': partial_text,
            'generation_status': 'partial',
            'expected_pages': expected_pages,
            'generation_error': generation_error[:500] if generation_error else None,
        }
        self.story_repo.update(story_id, user_id, payload)
        print(
            f"[PERF] story_update_partial DONE story_id={story_id} "
            f"total={time.time() - t_partial_update:.2f}s"
        )

    def _language_and_character_blocks(self, request: GenerateStoryRequest, companion: Optional[dict]) -> Dict[str, str]:
        language_name = SUPPORTED_LANGUAGES.get(request.storyLanguageCode, 'English')
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        effective_theme = (
            request.customTheme
            if request.customTheme
            else self._localized_theme_label(request.theme, language_code)
        )
        localized_companion = self._localized_companion(companion, language_code)

        companion_line = self._no_companion_required_text(language_code)
        if localized_companion:
            companion_line = (
                f"Include {localized_companion['name']} naturally in the story. "
                f"They are described as: {localized_companion['description']}. "
                "Make them warm, helpful, and bedtime-appropriate."
            )

        family_characters = request.characters or []
        if family_characters:
            character_lines = []
            for character in family_characters[:3]:
                relationship = self._localized_relationship_label(character.relationship, language_code)
                character_lines.append(f"- {character.name} ({relationship})")
            characters_block = '\n'.join(character_lines)
            character_instruction = (
                "Include these family members, friends, or pets naturally in the story if possible. "
                "Make sure each named character appears clearly at least once without overwhelming the bedtime tone. "
                "For pets, use ONLY the pet name and animal type provided. Do not invent colour, breed, markings, size, collar, eye colour, or other physical details. "
                "If a pet is named Luna (cat), write about Luna the cat, not a fluffy/black/orange/striped cat unless the parent explicitly provided that detail.\n"
                f"{characters_block}"
            )
        else:
            character_instruction = self._no_extra_characters_required_text(language_code)

        return {
            'language_name': language_name,
            'effective_theme': effective_theme,
            'companion_line': companion_line,
            'character_instruction': character_instruction,
        }

    def _first_page_age_prompt_rules(self, age: Any) -> str:
        """Compact age-specific Page 1 rules.

        Page 1 is the speed-critical path. Do not include the full age,
        vocabulary, cognitive-load, and emotional engines here. Those richer
        rules still apply to the background continuation/full-story prompts.
        """
        child_age = self._safe_child_age(age)
        if child_age == 0:
            return """AGE-SPECIFIC PAGE 1 RULES — AGE 0:
- Write for a baby listening to rhythm and familiar sounds, not for a child following a conventional plot.
- Use tiny spoken phrases, usually 1-5 words.
- Use familiar concrete words: name, mum/dad/family when provided, bed, moon, star, bear, dog, cat, bird, ball, cup, blanket, up, down, hello, night-night.
- Use repeated sound or movement patterns such as pat-pat, tap-tap, hop-hop, tweet-tweet, hush-hush.
- Keep one familiar place and one comforting sensory action.
- No problem-solving, mystery, clue, choice, quest, explanation, or abstract lesson.
- Real words must remain present; do not make the page sound-effects only.
- The page should feel like a personalised nursery read-aloud."""
        if child_age == 1:
            return """AGE-SPECIFIC PAGE 1 RULES — AGE 1:
- Write for a one-year-old listening with an adult.
- Use very short concrete sentences, usually 2-6 words.
- Use familiar nouns, simple verbs, repetition, animal sounds, movement sounds, colours, cuddles and simple actions.
- Keep one place, one tiny action, and at most one helper or animal.
- No reasoning chain, mystery, clue, choice, quest, multi-step plan, abstract feeling, or explanation.
- Prefer repeatable lines such as "Hop, hop, hop!" or "Hello, bunny!"
- The page should be easy to understand from sound and action alone."""
        if child_age == 2:
            return """AGE-SPECIFIC PAGE 1 RULES — AGE 2:
- Write a very simple toddler story with one tiny beginning-to-end idea.
- Use short concrete sentences, usually 3-8 words.
- Use familiar words, repetition, simple dialogue, sounds, colours and visible actions.
- One place, one tiny problem or wish, and at most one helper.
- Cause and effect must be immediate and obvious.
- No mystery, layered clue, complex choice, multi-step plan, abstract lesson, or busy magical world.
- The page should feel like a simple picture-book read-aloud."""
        if child_age <= 5:
            return """AGE-SPECIFIC PAGE 1 RULES — 3-5:
- Use clear early-childhood bedtime language.
- Most sentences should be 5-10 words.
- Use one clear place, one simple magical discovery, one small problem, and no more than one helper.
- Make cause and effect obvious: something changes, the child notices, then the child gently joins in.
- Use concrete words and simple visual humour only if it fits naturally.
- Avoid layered clues, several characters, abstract feelings, and poetic description."""
        if child_age <= 6:
            return """AGE-SPECIFIC PAGE 1 RULES — 6:
- Write like an early-reader bedtime story, not a children's novel.
- Most sentences should be 5-10 words.
- Use everyday spoken vocabulary and concrete actions.
- Use one clear place, one clear trigger, one clear problem, and one next step.
- Use no poetic narration, no abstract lesson language, and no crowded magical setup.
- Dialogue should be short and plain.
- If choosing between beautiful wording and easy wording, choose easy wording."""
        if child_age <= 8:
            return """AGE-SPECIFIC PAGE 1 RULES — 7-8:
- Use confident child-friendly adventure language.
- Most sentences should be 8-14 words.
- Establish one clear goal, one main helper or clue, and one memorable setting detail.
- A small mystery, delivery, rescue, repair, celebration, or misunderstanding may begin here.
- Include one reusable memory seed that can matter later.
- Keep the page clear; do not introduce several names, objects, places, and rules together."""
        return """AGE-SPECIFIC PAGE 1 RULES — 9-12:
- Use richer but still bedtime-safe language.
- Sentences may be more varied, but the opening must remain clear and quick to understand.
- Establish a stronger hook, one clear story problem, and one specific reason the child is involved.
- Allow a more interesting mystery, choice, responsibility, or world rule, but keep only one main thread.
- Include one emotionally useful memory seed, phrase, promise, or character detail.
- Avoid dense world-building, adult literary prose, or over-complicated setup."""

    def _canon_age_storytelling_block(self, request: GenerateStoryRequest) -> str:
        """Canon-specific audience calibration: Canon controls WHAT; audience controls HOW."""
        audience = self._story_world_audience(request)
        age_band = self._story_world_age_band(request)

        if age_band == '16+':
            level = """CANON READING/READ-ALOUD LEVEL — 16+:
- Use natural, sophisticated prose for an older teen/adult listener.
- Preserve the fullest traditional Canon telling supported by the protected source.
- Keep difficult events, motives and consequences intact rather than converting them into a children's substitute.
- Do not add gratuitous gore, sexual detail or invented mature material."""
        elif age_band == '13-15':
            level = """CANON READING/READ-ALOUD LEVEL — AGE 13-15:
- Use confident young-teen prose with richer vocabulary, layered dialogue, inference, atmosphere and emotional consequence.
- Preserve difficult Canon material with less softening than child editions while remaining non-graphic.
- Do not talk down to the listener or over-explain motives."""
        elif age_band == '0-4':
            level = """CANON READING/READ-ALOUD LEVEL — AGE 0-4:
- Use very short, concrete sentences and familiar words.
- Keep cause and effect explicit and easy to follow.
- Use brief natural dialogue only where it helps understanding.
- Describe frightening, violent, cruel or adult material very gently and without graphic detail."""
        elif age_band == '5-6':
            level = """CANON READING/READ-ALOUD LEVEL — AGE 5-6:
- Use Oxford-inspired early-reader clarity: mostly short sentences, one clear idea at a time, familiar vocabulary and concrete actions.
- Let important Canon moments happen as simple scenes with short dialogue and visible reactions.
- Keep motivations clear rather than abstract.
- Soften frightening, violent, cruel, sexual or otherwise adult presentation, but preserve the event and its cause when part of Canon."""
        elif age_band == '7-8':
            level = """CANON READING/READ-ALOUD LEVEL — AGE 7-8:
- Use Oxford-inspired confident early chapter-book storytelling.
- Use varied but clear sentences, richer child-friendly vocabulary, regular characterful dialogue and connected scenes.
- Let motives and feelings emerge through actions and dialogue rather than narrator summary.
- Important Canon moments should be dramatized as scenes, not reduced to plot-summary sentences."""
        elif age_band == '9-10':
            level = """CANON READING/READ-ALOUD LEVEL — AGE 9-10:
- Use Oxford-inspired middle-grade clarity with richer vocabulary, varied sentence structure, stronger dialogue, motives, anticipation and consequence.
- Allow the reader to infer some feelings and intentions.
- Give defining Canon scenes enough atmosphere and emotional weight to feel lived rather than reported."""
        else:
            level = """CANON READING/READ-ALOUD LEVEL — AGE 11-12:
- Use the strongest fluent-child level in the PillowTales Oxford-inspired scale.
- Use nuanced but clear vocabulary, varied sentence structure, layered dialogue, implication, motivation, atmosphere and emotional consequence.
- Do not talk down to the reader or over-explain feelings.
- Let major Canon scenes breathe with anticipation, reaction and subtext while remaining children's fiction and bedtime-safe."""

        storytelling_law = """

CANON STORYTELLING LAW — DRAMATISE, DO NOT INVENT:
- A faithful retelling is still a STORY, not a synopsis, timeline or encyclopedia entry.
- Dramatise authentic events through dialogue, reaction, body language, atmosphere, sensory detail, anticipation and emotional consequence.
- Never invent a new event, villain, helper, object, quest, power, solution or motivation merely to create drama.
- Prefer showing a protected event happening in-scene over summarising it as 'they decided', 'he failed', 'she rescued him', or 'the truth was revealed' when that event deserves narrative space.
- Dialogue may expand a Canon moment only when it preserves the recorded relationship, motivation, fact and outcome.

CANON FIDELITY — NO UNSUPPORTED EMBELLISHMENT:
- Dramatise only within facts, relationships, settings, actions, motivations and consequences supported by the approved Canon.
- Do not invent specific scenery, physical characteristics, possessions, gestures, emotions, locations or historical details merely to make a scene more vivid.
- Where Canon does not provide a specific factual detail, remain neutral rather than filling the gap.
- Dialogue and reactions may make an existing Canon moment immediate, but must not introduce a new factual claim.
"""

        if audience == '16_plus':
            return level + """

CANON 16+ FULL-TRADITIONAL-TELLING LAW — NON-NEGOTIABLE:
- CANON determines WHAT happens: required characters, relationships, events, event order, transformations, consequences and ending.
- Do NOT apply child-age safety softening to the Canon merely because the compatibility age field is 12.
- Do NOT omit, euphemise away, replace or substantially sanitise a protected death, killing, betrayal, punishment, cruelty, frightening supernatural event, marriage, parentage fact, pregnancy, childbirth, adult implication, transformation, consequence or traditional ending when it is genuinely supported by the protected Canon record.
- Tell difficult Canon events plainly and faithfully at an older-teen/adult literary level. Preserve their cause, seriousness, emotional consequence and place in the traditional story.
- Fuller does NOT mean more graphic. Do not invent gore, sexual detail, sadism, cruelty, violence, mature themes or sensational description that the protected source does not support.
- Do not modernise, moralise, excuse, censor or rewrite an authentic Canon event to make it more comfortable.
- Where the protected source is ambiguous or restrained, remain equally restrained. Never manufacture detail to make the story feel more 'uncut'.
- The result should be the fullest faithful telling PillowTales can support from its verified Canon data, not a child-safe substitute and not an embellished adult rewrite.
""" + storytelling_law

        return level + """

CANON AGE-ADAPTATION LAW — NON-NEGOTIABLE:
- CANON determines WHAT happens: required characters, relationships, events, event order, transformations, consequences and ending.
- AGE SAFETY determines HOW disturbing or adult material is expressed.
- READING LEVEL determines HOW sophisticated the prose, dialogue, inference, description and scene depth may be.
- Age adaptation may soften graphic violence, cruelty, horror, sexual intent, adult implications, punishment, death, pregnancy, childbirth or frightening imagery.
- Age adaptation MUST NOT delete a required event, relationship, parentage fact, marriage, birth, death, betrayal, transformation, consequence, cause, rescue, reunion or ending when necessary to the authentic story.
- If an adult or violent Canon event is essential, state it simply and safely rather than replacing it with a different event.
- Never remove marriage, parentage, pregnancy or birth if those facts explain who characters are or why later events happen; tell them without sexual detail.
- Do not sanitise so aggressively that the story stops making causal sense.
""" + storytelling_law + """
- For older children, increase scene depth and inference rather than simply using harder vocabulary.
- For younger children, simplify the same authentic scene rather than deleting it.
"""

    def _canon_authorial_voice_rules(self) -> str:
        """Canon-only prose guidance.

        This changes HOW protected folklore is told, never WHAT happens.
        It is intentionally separate from the standard Bedtime Story author
        rules so Bedtime Story quality, cadence, seven-page structure and
        generation behaviour remain untouched.
        """
        return """CANON AUTHORIAL VOICE — RETELL, NEVER REWRITE:
- Tell the protected folklore like a skilled human storyteller who knows the traditional story well.
- Canon controls every fact, event, relationship, motivation, cause, consequence, magical rule and ending. Authorial quality may improve only the expression of those protected facts.
- Stay as close as practical to the source meaning and sequence. Never 'improve' the folklore by adding a better motive, stronger destiny, extra prophecy, new explanation, new symbolism, new emotion, new dialogue meaning, or a more dramatic ending.
- Prefer direct, concrete, natural prose over grand, abstract or generic fantasy language.
- Let the recorded event create its own wonder, tension, humour or sadness. Do not inflate it with stock phrases such as 'a profound understanding', 'an extraordinary surge', 'the weight of the revelation', 'changed everything forever', 'otherworldly glow', 'magnificent', or close equivalents unless that exact idea is genuinely required by the protected source.
- When the Canon already makes the meaning clear through an action or consequence, do not explain the same meaning again in narration.
- Do not turn a concise traditional event into an encyclopedia-style summary of why the character later became important.
- Dialogue may make an authentic scene feel alive, but it must not invent information, motives, destiny, promises or interpretations absent from the protected Canon.
- If the protected source supports a concept such as fate or destiny, preserve that concept accurately and simply; do not amplify it beyond the source.
- Preserve unusual, abrupt or culturally specific traditional turns rather than smoothing them into a modern story formula.
- Write for the ear: natural spoken rhythm, clean sentences, specific actions and restrained description.
- The result should feel faithfully retold by an excellent children's/folklore author, not generated from a synopsis.
"""

    def _build_canon_first_page_prompt(self, request: GenerateStoryRequest, companion: Optional[dict]) -> str:
        blocks = self._language_and_character_blocks(request, companion)
        contract = self._canon_contract(request)
        title = contract.get('title') or 'Original Folk Story'
        age_band = self._story_world_age_band(request)
        max_chars = 820 if age_band in {'13-15', '16+'} else (560 if age_band in {'0-4', '5-6'} else 700)
        return f"""Write Page 1 only of a faithful canonical folklore retelling. Return only final JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.
- {self._first_page_language_style_block(request.storyLanguageCode)}

LISTENER CALIBRATION ONLY:
- Story Worlds audience: {self._story_world_audience(request)}
- Authoritative Story Worlds age band: {self._story_world_age_band(request)}
- The listener's name is intentionally not supplied to Canon generation.
- Never add or address the listener in the canonical prose.

{self._story_world_prompt_block(request)}

{self._canon_authorial_voice_rules()}

PAGE 1 CANON JOB:
- Use the exact canon title: {title}
- Begin directly inside the first required canonical scene.
- Do not use a random PillowTales opening seed or external bedtime frame.
- Do not invent a trigger, quest, object, helper, joke, mystery, moral or motivation.
- Do not mention, address, describe or refer to the listening child anywhere in the page.
- Only canonical characters may appear or participate.
- Preserve the first required event and its place in the sequence.
- Treat the first required event as the WHOLE recorded event. If it contains several linked actions, a deception, a revelation, or a consequence, do not stop after only the first part; include every defining part needed for that required event to be true in substance.
- IMPORTANT: actually TELL the defining action and consequence of the first required Canon event. Do not replace a specific protected act with vague summary wording such as 'caused harm', 'caused sadness', 'did something terrible', 'wickedness', or 'cruelty' when the Canon record states what happened.
- For 16+ specifically, if the protected first event contains death, killing, betrayal, punishment, cannibalism, frightening supernatural action, or another difficult event, state that event plainly and faithfully. Do not euphemise it away merely because the compatibility age field is 12.
- Do not solve or skip ahead.

AGE, STORYTELLING AND SAFETY:
{self._canon_age_storytelling_block(request)}

{self._natural_name_pronoun_rules(protect_canon_names=True)}
{self._natural_read_aloud_cadence_rules()}
- Maximum {max_chars} characters.
- 4-6 read-aloud sentences in 1-2 short paragraphs.
- Clear, warm and bedtime-safe, but factually faithful.

JSON ONLY:
{{"title":{json.dumps(str(title), ensure_ascii=False)},"pages":["page 1 text"]}}
- The returned title must match exactly.
"""

    def _canon_event_budget_block(self, request: GenerateStoryRequest, next_page_number: int) -> str:
        """Guide Canon progress without imposing a total page count.

        Story Worlds Canon is source-led: required events determine length. The
        page number is used only to keep each continuation moving forward, never
        as a deadline for compressing or omitting Canon material.
        """
        contract = self._canon_contract(request)
        events = contract.get("required_events") or []
        if not isinstance(events, list) or not events:
            return ""
        clean_events = [str(event).strip() for event in events if str(event).strip()]
        if not clean_events:
            return ""
        minimum_narrative_pages = self._canon_minimum_narrative_pages(request)
        return f"""CANON EVENT PROGRESSION — PAGE {next_page_number}:
- The protected record contains {len(clean_events)} ordered required Canon events.
- The minimum narrative breadth for this source is {minimum_narrative_pages} pages. This is a floor, NOT the final target: continue longer whenever Canon requires it.
- Before Page {minimum_narrative_pages}, do not rush through the whole remaining sequence or reach the protected ending early. Preserve enough consecutive Canon material for later pages so the story reads as scenes rather than a synopsis.
- Before writing, compare the EXISTING PAGES against required_events from the first event onward. Identify the earliest event that is missing or only partly told. That exact event is the next Canon obligation.
- Never infer that an event happened merely because a later consequence appears. A required event counts as complete only when its defining action and consequence are actually present in the prose.
- Continue with that earliest unfinished required event and then move into the next consecutive required event when the first one is naturally complete.
- A page may cover more than one consecutive Canon event when those events are brief or directly connected, but before the minimum breadth floor do not consume the remaining sequence so quickly that later pages would have nothing new to tell.
- Preserve every defining event in substance and in order. Never omit, reorder, replace or summarise away a protected event merely to shorten the story.
- For a 16+ audience, if the next required event includes killing, death, betrayal, punishment, cannibalism, frightening supernatural action or another difficult defining act, state what actually happens plainly enough to preserve its cause and consequence. Keep it non-gratuitous, but never replace it with vague harm, sadness, cruelty or wrongdoing.
- Be concise: once an event is clear and complete, move forward. Do not add extra dialogue, reactions, atmosphere or description merely to make the event longer.
- Prefer a natural faithful telling with enough scene development for first-listen comprehension; do not optimise for the fewest possible pages.
- When every required event and the protected ending have genuinely been completed AND the minimum narrative breadth has been reached, end that natural final page exactly with The End.
- If Canon still remains, stop at a natural scene boundary without The End and continue on the next page.
"""

    def _canon_page_pacing_block(self, request: GenerateStoryRequest, next_page_number: int) -> str:
        """Preserve page-level pacing while allowing Canon to choose its length."""
        if next_page_number == 2:
            stage = "Continue the early canonical sequence without rushing past defining setup."
        elif next_page_number == 3:
            stage = "Move naturally through the next canonical scene or consequence in recorded order."
        else:
            stage = "Continue from the exact next unfinished canonical scene or consequence in recorded order."
        minimum_narrative_pages = self._canon_minimum_narrative_pages(request)
        return f"""CANON PAGE {next_page_number} PACING — SOURCE-LED, CONCISE:
- {stage}
- This source has a Canon minimum narrative breadth of {minimum_narrative_pages} pages. Before that floor, do not finish the whole protected sequence or compress several substantial events merely to reach the ending sooner.
- Treat this as one clean reader page, not as a synopsis and not as an expanded chapter.
- Tell each required action clearly, then move forward as soon as that action is complete.
- Use only enough dialogue, reaction and setting detail to make the Canon easy to follow. Do not pad a simple event.
- If the next consecutive required event naturally fits on the same page, it may begin or continue, but before the minimum breadth floor leave later protected events for later pages rather than collapsing the sequence into summary.
- Do not rush, omit or soften protected Canon merely because the page is becoming full.
- Once the minimum breadth floor has been reached, do not hold back a genuinely completed ending to manufacture another page.
- Canon completeness plus narrative breadth determines when the story ends; the floor never forces omission or a fixed final count.
- The preferred telling is complete and economical without being compressed: faithful enough to preserve every defining event, spacious enough to understand on first read-aloud, concise enough for comfortable narration.
- If all required Canon material is now complete AND Page {next_page_number} is at or beyond the minimum breadth floor, close naturally inside the canonical narrative and end exactly with The End.
- If required Canon material remains, do not write The End.
"""

    def _build_canon_emergency_closing_page(
        self,
        request: GenerateStoryRequest,
        title: str,
    ) -> str:
        """Deterministic Canon close used only as a last-resort Page 7.

        It adds no listener, parent, narrator or new folklore facts and is safe
        only when semantic review confirms that Pages 1-6 already contain the
        complete Canon ending.
        """
        lang = (request.storyLanguageCode or "en").lower()[:2]
        templates = {
            "en": "The old story had reached its true ending. Nothing more was added, and the tale was complete.",
            "es": "El antiguo cuento había llegado a su verdadero final. No se añadió nada más y la historia quedó completa.",
            "fr": "Le vieux récit avait atteint sa véritable fin. Rien ne fut ajouté, et l'histoire était complète.",
            "de": "Die alte Geschichte hatte ihr wahres Ende erreicht. Nichts wurde hinzugefügt, und die Erzählung war vollständig.",
            "it": "L'antico racconto aveva raggiunto il suo vero finale. Non fu aggiunto altro e la storia era completa.",
        }
        page = templates.get(lang, templates["en"])
        return self._ensure_the_end(page)


    def _build_canon_remaining_pages_prompt(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        existing_pages: list[str],
        remaining_page_count: int,
        next_page_number: int,
    ) -> str:
        blocks = self._language_and_character_blocks(request, companion)
        existing_pages_text = "\n\n".join(
            f"Page {idx + 1}: {page}" for idx, page in enumerate(existing_pages or [])
        )
        final_page_number = next_page_number + remaining_page_count - 1
        pacing_block = self._canon_page_pacing_block(request, next_page_number)
        event_budget_block = self._canon_event_budget_block(request, next_page_number)
        return f"""Continue a faithful canonical folklore retelling. Return only JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.

{self._story_world_prompt_block(request)}

{self._canon_authorial_voice_rules()}

{event_budget_block}

EXISTING PAGES:
{existing_pages_text}

CANON CONTINUATION JOB:
- Write exactly {remaining_page_count} new page(s): Page {next_page_number} through Page {final_page_number}.
- First compare the EXISTING PAGES with CANON RECORD.required_events in order. Find the earliest required event that is absent or only partly told. Continue from that exact Canon obligation; never jump past it because later events seem easier to narrate.
- A required event is not complete when it is merely implied by a later consequence. Its defining action and consequence must appear in substance.
- Continue from the exact next required canon scene or event.
- Preserve required scene order and event order.
- Do not recap, reorder, merge away, replace, or reinterpret defining events.
- Do not create a new child-led mission.
- Do not use parent theme or moral.
- Do not introduce a random magical object, helper, villain, clue, side quest, reward, motivation or solution.
- The listening child must remain completely outside the story. Do not mention, address, describe or refer to the child anywhere; only canonical characters may participate.
- Dialogue may be improved only when it preserves the recorded meaning and motivation.
- Keep cultural names and pronunciation guidance intact.

{self._canon_age_storytelling_block(request)}

{self._natural_name_pronoun_rules(protect_canon_names=True)}

{self._narrative_progression_repetition_rules()}
{self._natural_read_aloud_cadence_rules()}

- Each page MUST contain exactly 2 short paragraphs and normally 5-7 read-aloud sentences.
- Target 90-140 words. Never exceed 160 words unless the target language genuinely requires a different character/word shape.
- Keep paragraphs compact. Do not split one page into many tiny paragraphs.
- Do not pad a page to reach the target. If the current required event is complete, continue into the next consecutive required event when it fits naturally.
- SCENE, NOT SYNOPSIS: show defining actions clearly, but use only the detail needed to understand what happened and why the next Canon event follows.
- Do not turn a short Canon event into a full page merely for atmosphere, dialogue or reactions.
- Never invent a new causal mechanism, magical explanation, object, weather event, transformation, moral or cultural explanation to create length. Atmosphere may surround a canonical event but must not become the reason the canonical outcome happens.
- If the Canon record says an outcome simply happens (for example something scatters, is lost, is given or is transformed), preserve that outcome without inventing a new folklore explanation for HOW it happened unless the selected source baseline supplies one.

{pacing_block}

CANON COMPLETION RULES:
- There is no fixed total page count for Story Worlds Canon.
- The source-derived minimum narrative breadth is {self._canon_minimum_narrative_pages(request)} pages; this is a floor only, never a forced final count.
- Do not omit, merge, compress or summarise away protected Canon material to fit a page number.
- Before the minimum breadth floor, do not write The End and do not consume the whole remaining Canon sequence merely because it can be summarised compactly.
- At or beyond the minimum breadth floor, if every required Canon event and the protected ending are fully complete on this page, end naturally inside the canonical narrative and then write exactly: The End.
- If required Canon material remains after this page, do NOT write The End and do NOT add a bedtime conclusion, epilogue or listener frame.

OUTPUT JSON:
{{"pages":["new page text"]}}
- Return exactly {remaining_page_count} string(s).
- No notes, markdown or extra keys.
"""

    def _build_canon_first_page_fallback(self, request: GenerateStoryRequest, companion: Optional[dict]) -> Dict[str, Any]:
        """Fail closed if Canon Page 1 cannot be generated safely.

        Canon Page 1 must be real narrative prose. A deterministic fallback built
        from source-control text can expose editorial instructions or create a
        synopsis-sized opening that Pages 2+ then repeat. Do not manufacture a
        Canon page locally. Keep the existing Page-1-first architecture: the
        normal Gemini Page 1 still returns independently and Pages 2+ still load
        in the background; this path is reached only after Page 1 generation has
        already failed or timed out.
        """
        raise HTTPException(
            status_code=503,
            detail='Canonical story generation is temporarily unavailable. Please try again.',
        )


    def _living_world_adapt_original_rules(self, rules: str) -> str:
        """Adapt mature PillowTales quality rules for Living World episodes.

        The original engine remains the quality authority. This adapter removes
        parent-moral requirements and translates plot-role references from the
        listening child to the established Story World protagonist without
        weakening audience-facing child-readability guidance.
        """
        if not rules:
            return ""

        adapted_lines: list[str] = []
        for raw_line in str(rules).splitlines():
            line = raw_line
            lower = line.lower()

            # Living World has no parent-selected moral. Remove moral-specific
            # instructions rather than leaving contradictory remnants.
            if "moral" in lower:
                continue

            replacements = (
                ("child-led decision", "protagonist-led decision"),
                ("child-led solution", "protagonist-led solution"),
                ("The child must", "The protagonist must"),
                ("the child must", "the protagonist must"),
                ("The child should", "The protagonist should"),
                ("the child should", "the protagonist should"),
                ("The child's", "The protagonist's"),
                ("the child's", "the protagonist's"),
                ("where the child started", "where the protagonist started"),
                ("why the child is involved", "why the protagonist is involved"),
                ("because A happened, the child did B", "because A happened, the protagonist did B"),
                ("with the child", "with the protagonist"),
                ("by the child", "by the protagonist"),
                ("the child discovers", "the protagonist discovers"),
                ("the child notices", "the protagonist notices"),
                ("the child remembers", "the protagonist remembers"),
                ("the child says", "the protagonist says"),
                ("the child does", "the protagonist does"),
                ("the child keeps", "the protagonist keeps"),
                ("the child gives", "the protagonist gives"),
                ("the child or supporting character", "the protagonist or supporting character"),
                ("the child and important characters", "the protagonist and important characters"),
                ("child or helper", "protagonist or helper"),
                ("Return the child", "Return the protagonist"),
                ("return the child", "return the protagonist"),
                ("Give the child an emotional reward", "Give the protagonist an emotional reward"),
                ("give the child an emotional reward", "give the protagonist an emotional reward"),
                ("The child and parent should", "The listener and parent should"),
                ("the child and parent should", "the listener and parent should"),
                ("for the child", "for the listener"),
            )
            for old, new in replacements:
                line = line.replace(old, new)

            adapted_lines.append(line)

        return "\n".join(adapted_lines).strip()

    def _living_world_depth_contract(self, age: Any) -> str:
        """Age-aware page depth derived from the original 115-155 word contract."""
        child_age = self._safe_child_age(age)
        if child_age <= 4:
            target = "55-80"
        elif child_age <= 6:
            target = "75-105"
        elif child_age <= 8:
            target = "105-135"
        elif child_age <= 10:
            target = "115-145"
        else:
            target = "120-155"

        return f"""LIVING WORLD STORY DEPTH — INHERITED FROM THE ORIGINAL PILLOWTALES ENGINE:
- Create exactly 7 substantial pages.
- Each page should normally contain about {target} words.
- Each page should normally contain 5-7 read-aloud sentences in 2 short paragraphs.
- Do not create one strong opening followed by thin summary pages.
- Do not pad with repeated description, recap, wandering, or extra lore merely to reach length.
- Earn the length through action, dialogue, character behaviour, clues, choices, complications, consequences and callbacks.
- Every page must contain a meaningful story beat that changes what happens next.
- One real complication or setback is mandatory before the decisive resolution.
- At least one supporting character should have a distinctive job, habit, phrase, worry, tool or behaviour that affects the plot.
- Include at least one memorable visual, magical or funny moment that a child could describe tomorrow.
- Reuse at least one early story detail later with purpose.
"""

    def _living_world_inherited_quality_rules(self, request: GenerateStoryRequest) -> str:
        """Compile compatible mature PillowTales rules for Story Worlds."""
        story_flow = self._living_world_adapt_original_rules(self._story_flow_rules())
        literary = self._living_world_adapt_original_rules(self._literary_polish_rules())
        clarity = self._living_world_adapt_original_rules(self._story_clarity_rules())
        character_memory = self._living_world_adapt_original_rules(self._character_memory_rules())
        emotional_cohesion = self._living_world_adapt_original_rules(self._emotional_cohesion_rules())
        ending = self._living_world_adapt_original_rules(self._ending_engine_rules())

        return f"""ORIGINAL PILLOWTALES QUALITY ENGINE — ACTIVE FOR THIS LIVING WORLD EPISODE:

{self._oxford_inspired_age_profile_block(request.age)}

{self._age_readability_block(request.age)}

{self._age_vocabulary_block(request.age)}

{self._age_quality_control_block(request.age)}

{clarity}

{story_flow}

{self._narrative_progression_repetition_rules()}
{self._natural_read_aloud_cadence_rules()}

{character_memory}

{emotional_cohesion}

{literary}

SHOW, DON'T EXPLAIN — LIVING WORLD:
- Do not narrate conclusions the scene has already shown.
- Avoid summary sentences such as "This was a deeper problem than they expected", "This was different from anything they had seen", or "The situation was becoming serious".
- Show escalation through what changes: a failed attempt, a character reaction, a consequence, a silence, a damaged plan, a new obstacle, or short dialogue.
- Prefer a visible or audible consequence over an abstract explanation.
- Let the listener infer simple emotions and significance at the level appropriate to the Oxford-inspired age profile.

{self._living_world_depth_contract(request.age)}

LIVING WORLD ADAPTATION:
- Wherever the original PillowTales engine expects the listening child to make the choice or solve the problem, the established Story World protagonist performs that role instead.
- The listening child remains completely outside the plot.
- Parent-selected theme and parent-selected moral are disabled.
- Story World Source Canon, continuity, protected names, geography, relationships, institutions, creatures and powers override generic creative suggestions.
- A new detail invented for this episode is story-local unless continuity explicitly marks it as persistent. Do not write a one-off invention as though it has always been established world canon.
- Write the finished story entirely in the requested story language. Preserve protected proper names exactly, but translate ordinary descriptive wording and non-protected invented labels naturally.
- Do not modernise the world merely because the premise resembles a modern situation. Express institutions and conflicts in language and imagery that belong naturally to this Story World.
- Avoid adult labels such as politics, bureaucracy, policy, administration or governance when a child-friendly world-specific description can show the same idea.
- The world may contain leadership contests, councils, promises, rules, disagreements, danger, mysteries, rivals or defence, but present them as story events rather than adult explanation.

ENDING QUALITY — ADAPTED FROM THE ORIGINAL ENGINE:
{ending}
"""

    def _living_world_age_style_block(self, age: Any) -> str:
        """Age calibration specifically for Story World Living World episodes.

        This is prompt-only and does not change page count, Page-1-first,
        background generation, narration, polling, storage, or reader flow.
        """
        child_age = self._safe_child_age(age)

        if child_age <= 4:
            return """LIVING WORLD AGE STYLE — AGE 0-4:
- Use very simple read-aloud language and one obvious problem.
- Most sentences should be 5-9 words.
- Use concrete actions and familiar feelings.
- Avoid lore-heavy explanation, abstract ideas, politics, symbolism, and long descriptions.
- Keep named characters and locations to the minimum needed to follow the episode."""
        if child_age <= 6:
            return """LIVING WORLD AGE STYLE — AGE 5-6:
- Use plain early-reader adventure language.
- Most sentences should be 5-10 words.
- Use one action or idea per sentence.
- Prefer common verbs and concrete nouns.
- Avoid abstract phrases, formal language, layered motives, and lore explanations.
- If a sentence sounds impressive but harder to understand, simplify it."""
        if child_age <= 8:
            return """LIVING WORLD AGE STYLE — AGE 7-8:
- Write for an eight-year-old listening at bedtime, not for a ten-year-old reader.
- Most sentences should usually be 10-18 words, matching the Oxford-inspired age profile. Shorter sentences are welcome for pace and dialogue.
- Prefer everyday words and concrete actions over abstract or literary wording.
- Keep dialogue short and natural.
- Avoid phrases such as "in their everyday concerns", "familiar longing", "urgent sense of purpose", "shared a silent worry", "magical imbalance", "protective measure", or similar adult-sounding abstractions.
- Explain unusual world rules through what characters see and do, not through long narration.
- Use no more than one important new idea per paragraph.
- A child should understand what happened on the first listen without needing a word explained.
- Rich folklore names and places may remain exact; simplify the surrounding English instead."""
        if child_age <= 10:
            return """LIVING WORLD AGE STYLE — AGE 9-10:
- Use clear middle-grade bedtime language with controlled detail.
- Most sentences should usually be 12-22 words, matching the Oxford-inspired age profile, while keeping read-aloud clarity.
- Allow richer motives and world detail, but keep the central action easy to follow.
- Prefer active scenes and dialogue over abstract explanation."""
        return """LIVING WORLD AGE STYLE — AGE 11-12:
- Use richer children's fiction language while remaining read-aloud friendly.
- Allow more nuance, but avoid adult literary density.
- Keep the main problem and cause-and-effect clear on every page."""

    def _build_folk_adventure_first_page_prompt(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
    ) -> str:
        blocks = self._language_and_character_blocks(request, companion)
        child_age = self._safe_child_age(request.age)
        max_chars = 650 if child_age <= 6 else 900 if child_age <= 8 else 1050
        seed = self._select_living_world_episode_seed(request) or {}
        return f"""Write Page 1 only of a PillowTales Living World episode. Return only final JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.
- {self._first_page_language_style_block(request.storyLanguageCode)}

LISTENER PROFILE:
- Listening child: {request.childName}
- Listening age: {request.age}
- The child is outside the adventure itself.
- The child's name may appear ONLY in the external bedtime invitation at the very start of Page 1.
- After that invitation, never make the listener a character, witness, dreamer, helper, narrator, visitor or participant.
- No moral is requested.

{self._story_world_prompt_block(request)}

{self._living_world_inherited_quality_rules(request)}

{self._natural_name_pronoun_rules(protect_canon_names=True)}

PAGE 1 LIVING WORLD JOB:
- Use this selected episode seed as the central premise: {json.dumps(seed, ensure_ascii=False)}
- FIRST PARAGRAPH ONLY: write a brief 1-2 sentence personalised bedtime invitation using {request.childName}. Invite the child to snuggle down/get cosy and get ready to hear or visit this Story World. Write the invitation naturally in {blocks['language_name']}; do not translate protected Story World names.
- SECOND PARAGRAPH: begin the actual episode immediately inside the selected Story World with an established or continuity-approved world character taking action.
- Choose the protagonist only from Source Canon or Living World continuity. Never hardcode a character from another Story World.
- After the first paragraph, do not mention or refer to the listening child anywhere in the episode.
- The bedtime invitation is external framing only; the actual plot must not start in the child's bedroom, ordinary beach, home or dream.
- Do not use whispering waves, humming shells, shimmering objects, forgotten memories, lost wishes, magical fragments, ribbons or vague calls for help.
- Establish a concrete world-specific disruption, opportunity, discovery, rivalry, event or threat.
- Make the selected Story World operationally necessary to what happens.
- The anchor characters, powers, places, institutions or continuity must materially affect the plot.
- Give the protagonist a clear immediate objective by the end of Page 1.
- Do not solve it yet.
- Title the episode around the world character, place, event or problem; do not automatically put the listening child's name in the title.

AGE AND LENGTH:
{self._living_world_age_style_block(request.age)}
- Maximum {max_chars} characters for this fast Page 1 response.
- Aim for a substantial opening rather than a synopsis: normally 5-7 read-aloud sentences in 2 short paragraphs.
- Establish character, place, concrete problem and immediate objective through scene action rather than explanation.
- Adventure can be exciting; bedtime-safe does not mean passive or overly gentle.

JSON ONLY:
{{"title":"...","pages":["page 1 text"]}}
"""

    def _build_first_page_prompt(self, request: GenerateStoryRequest, companion: Optional[dict]) -> str:
        if self._is_canon_request(request):
            return self._build_canon_first_page_prompt(request, companion)
        if self._is_folk_adventure_request(request):
            return self._build_folk_adventure_first_page_prompt(request, companion)
        if self._v8_applies(request):
            return self._build_first_page_prompt_v8(request, companion)

        blocks = self._language_and_character_blocks(request, companion)

        opening_seed = self._select_opening_seed(request)
        opening = opening_seed["sentence"]
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        child_age = self._safe_child_age(request.age)
        story_world_block = self._story_world_prompt_block(request)
        first_page_budget = self._standard_bedtime_page_budget(
            request.age,
            1,
            request.storyLanguageCode,
        )

        if child_age == 0:
            age_contract = (
                "AGE 0 OVERRIDES the generic hook rules above: this is a baby listening/rhythm page, not a conventional plot. "
                "Use real familiar words plus repeated sounds, 1-5 word phrases, one place and one comforting action. "
                "No mystery, problem-solving, plan, choice, clue, quest or abstract moral."
            )
            max_chars = "240"
        elif child_age == 1:
            age_contract = (
                "AGE 1 OVERRIDES the generic hook rules above: use 2-6 word concrete sentences, repetition, animal/movement sounds, "
                "one place and one tiny action. At most one helper/animal. No reasoning chain, mystery, clue, plan, choice, quest or abstract explanation."
            )
            max_chars = "320"
        elif child_age == 2:
            age_contract = (
                "AGE 2 OVERRIDES the generic hook rules above: tell one very simple picture-book idea with 3-8 word sentences, "
                "one place, one tiny problem or wish, at most one helper, obvious cause/effect and no layered mystery or multi-step plan."
            )
            max_chars = "380"
        elif child_age <= 5:
            age_contract = "Use preschool bedtime language: short clear sentences, one place, one small funny or curious problem, obvious cause and effect."
            max_chars = "520"
        elif child_age <= 6:
            age_contract = "Use age-6 early-reader language: everyday words, 5-10 word sentences, one clear problem or wish, no poetic or abstract wording."
            max_chars = "560"
        elif child_age <= 8:
            age_contract = "Use young-child adventure language: clear sentences, one memorable character idea, one goal, no crowded setup."
            max_chars = "620"
        else:
            age_contract = "Use older-child bedtime language: richer but clear, one hook, one reason the child is involved."
            max_chars = "700"

        freshness_block = _quality.avoid_repeats_block(
            request, self._recent_story_history(request), companion
        )
        self._record_rule_fingerprints(request)
        oxford_vocab_block = (
            self._age_vocabulary_block(request.age).strip() + "\n"
            if _quality.prompts_v5_enabled() else ""
        )
        custom_theme_text = str(request.customTheme or "").strip()
        if custom_theme_text:
            # A parent-typed theme is specific ("Horse summer camp"); a preset
            # opening world (e.g. a lighthouse cafe) would fight it. Open
            # directly inside the parent's theme instead. The selected seed is
            # still kept for the instant local fallback.
            opening_instruction = (
                f'- Open directly inside the parent\'s chosen theme: "{custom_theme_text}". Build the setting, '
                "the first image and the hook from that theme itself. Do not open in an unrelated place "
                "and then travel to the theme."
            )
            _quality.get_trace(request).setdefault("seed", {})["prompt_opening"] = "custom_theme_direct"
        else:
            opening_instruction = f'- Start from this theme-matched opening idea, rewritten naturally: "{opening}"'

        return f"""Write Page 1 only. Do not plan or analyse. Return only final JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.
- {self._first_page_language_style_block(language_code)}
{self._bedtime_native_editorial_block(language_code, compact=True)}

STORY FACTS:
- Child: {request.childName}
- Internal reading age: {request.age}. This controls writing level only. Never state the numerical age in the story prose.
- Theme: {blocks['effective_theme']}
- Moral: {request.moral}

STORY WORLD ISOLATION:
- This is a standard PillowTales story unless Story World context is explicitly present below.
- Do not import characters, places, canon, continuity, terminology or institutions from any Story World into a standard story.

{story_world_block}

{self._children_author_voice_rules()}
{self._first_page_spine_setup_rules(request)}
{self._natural_name_pronoun_rules()}
{self._standard_bedtime_first_page_quality_rules(request)}
{self._natural_read_aloud_cadence_rules()}
{oxford_vocab_block}{_quality.pronoun_block(request)}{freshness_block}
PAGE 1 JOB:
- Write like a relaxed children's author starting a favourite bedtime adventure.
{opening_instruction}
- Show who the story is about, where they are, and what makes today different.
- Give the story one clear child-friendly hook: a funny wish, silly mistake, odd visitor, simple problem, useful mystery, or goal the child wants to achieve.
- The hook should fit the chosen theme and make the child want to hear Page 2.
- Treat the selected theme as a promise to the child. Introduce its central subject or a direct path to it now; do not save the main themed character or experience for the final page.
- Give the hook real story value; do not rely only on a glowing object or unexplained magical light.
- Include one small memorable detail a child might repeat tomorrow.
- Keep one clear next step for Page 2.
- Do not solve the story yet.

AGE CONTRACT:
- {age_contract}

STYLE LIMITS:
- Maximum {max_chars} characters for page text.
- Target {first_page_budget['target_min']}-{first_page_budget['target_max']} {first_page_budget['unit_label']} for Page 1.
- Hard maximum: {first_page_budget['hard_max'] if first_page_budget['hard_max'] is not None else max_chars} {first_page_budget['unit_label'] if first_page_budget['hard_max'] is not None else 'characters'}.
- Page 1 is an opening page, not a mini-chapter. Establish the hook economically and leave the next story beat for Page 2.
- Age 0: 2-5 tiny read-aloud sentences.
- Age 1: 3-6 very short read-aloud sentences.
- Age 2: 3-6 short read-aloud sentences.
- Age 3+: 4-6 read-aloud sentences.
- Use simple words and concrete actions.
- Make it sound like a parent reading a picture book, not an adult fantasy novel.
- Harmless silliness is welcome if it fits the story.
- Avoid decorative overload and repeated AI words such as glowing, shimmering, sparkling, moonlit, softly, slowly, sleepy.
- Do not describe the child as little, small, tiny, young, or physically childlike.
- Do not write phrases like small hands, little feet, little girl, little boy, or young explorer.
- Refer to the child by name or pronouns.

COMPANION:
- {blocks['companion_line']}

CHARACTERS:
- {blocks['character_instruction']}

JSON ONLY:
- Story text must be plain prose only: no Markdown, asterisks, underscores, headings, bullets, backticks, or formatting notation.
{{"title":"The Sleepy Dragon","pages":["page 1 text"]}}
- Replace "The Sleepy Dragon" with a real short title for this story.
- Never return placeholder titles such as "Short title", "Title", or "Story Title".
"""

    def _v8_applies(self, request: GenerateStoryRequest) -> bool:
        """v8 (BEDTIME_V8=1): standard Bedtime Stories, ages 3+ only."""
        return (
            _v8mod.v8_enabled()
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
            and self._safe_child_age(request.age) >= 3
        )

    def _age_standard(self, request: GenerateStoryRequest) -> str:
        """The age standard given to the judge, editor and scorer (v8: the same cleaned standard the writer gets)."""
        block = self._age_vocabulary_block(request.age)
        return _v8mod.clean_vocabulary(block) if self._v8_applies(request) else block

    def _store_v8_outline(self, request: GenerateStoryRequest, story_data: Dict[str, Any]) -> None:
        """Keep the chosen story's outline for the planner (best-of already stored it; this covers one candidate)."""
        state = _quality.get_state(request)
        if not state.get("v8_outline"):
            outline = _v8mod.clean_outline((story_data or {}).get("outline"))
            if outline:
                shapes = state.get("v8_shape_options") or []
                if shapes and outline.get("plot_shape") not in shapes:
                    outline["plot_shape"] = shapes[0]
                state["v8_outline"] = outline
        (story_data or {}).pop("outline", None)
        _quality.trace_set(request, "v8_outline", state.get("v8_outline") or "missing")

    def _build_first_page_prompt_v8(self, request: GenerateStoryRequest, companion: Optional[dict]) -> str:
        """v8 Page 1: one instruction per idea, plus a private outline of the whole story in the same call."""
        blocks = self._language_and_character_blocks(request, companion)
        opening_seed = self._select_opening_seed(request)
        opening = opening_seed["sentence"]
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        child_age = self._safe_child_age(request.age)
        budget = self._standard_bedtime_page_budget(request.age, 1, request.storyLanguageCode)
        max_chars = "520" if child_age <= 5 else "560" if child_age <= 6 else "620" if child_age <= 8 else "700"
        history = self._recent_story_history(request)
        state = _quality.get_state(request)
        shapes = _v8mod.choose_shapes(child_age, history.get("plot_shapes") or [], count=max(1, _quality.page1_candidate_count()))
        state["v8_shape_options"] = shapes
        _quality.trace_set(request, "prompt_version", "v8")
        _quality.trace_set(request, "v8_build", _v8mod.current_build())
        self._record_rule_fingerprints(request)
        custom_theme_text = str(request.customTheme or "").strip()
        if custom_theme_text:
            opening_instruction = (
                f'- Open directly inside the parent\'s chosen theme: "{custom_theme_text}". Build the setting, '
                "the first image and the hook from that theme itself; do not open somewhere unrelated and travel to it."
            )
            _quality.get_trace(request).setdefault("seed", {})["prompt_opening"] = "custom_theme_direct"
        else:
            opening_instruction = f'- Start from this theme-matched opening idea, rewritten naturally: "{opening}"'
        moral_line = f"- Moral (private; never name it or explain it): {request.moral}\n" if self._moral_requested(request) else ""
        comfort = _quality.comfort_theme_block(request)
        hard_max = budget["hard_max"] if budget["hard_max"] is not None else max_chars
        return f"""Write Page 1 only of a seven-page PillowTales story, plus a short private outline of the whole story. Return only JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.
- {self._first_page_language_style_block(language_code)}
{self._bedtime_native_editorial_block(language_code, compact=True)}

STORY FACTS:
- Child: {request.childName}
- Theme: {blocks['effective_theme']}
{moral_line}- This is a standard PillowTales story: do not import characters, places or terms from any Story World.
{self._story_world_prompt_block(request)}
{_v8mod.design_block(child_age)}

{_v8mod.language_block(child_age, self._age_vocabulary_block(request.age))}
{_v8mod.voice_block(child_age)}

{_v8mod.peril_block(child_age)}

{_quality.pronoun_block(request)}{_quality.avoid_repeats_block(request, history, companion)}{(comfort + chr(10)) if comfort else ""}
{_v8mod.shape_line(shapes[0], child_age) if shapes else ""}

PAGE 1 JOB:
{opening_instruction}
- Begin the first sentence in a fresh way (a sound, an action, a line of dialogue, a surprising detail or the place
  itself), never with the child's name followed by lived, loved or visited.
- Show who the story is about, where they are and what makes today different. If the world has an unusual custom,
  show in one short sentence why the child is part of it (their job, their turn, their favourite place).
- Show the big idea on this page, bring the theme in, and give the child something to want or do.
- End with a reason to hear Page 2. Do not solve anything yet.
- Only family the parent added may appear (never invent a mum, dad, grandparent, sibling, aunt or uncle).

LENGTH: target {budget['target_min']}-{budget['target_max']} {budget['unit_label']}; hard maximum {hard_max} {budget['unit_label'] if budget['hard_max'] is not None else 'characters'}; at most {max_chars} characters; 4-6 read-aloud sentences. An opening page, not a mini-chapter.

COMPANION:
- {blocks['companion_line']}

CHARACTERS:
- {blocks['character_instruction']}

{_v8mod.trope_bans()}

{_v8mod.outline_instructions()}

JSON ONLY:
{{"title":"<a short, specific title>","pages":["page 1 text"],"outline":{{"want":"...","solution_object":"...","solution_seen_on_page":2,"big_moment":"...","ending":"...","time_of_day":"...","plot_shape":"..."}}}}
- The title is about the child's own adventure and its big idea; never a placeholder such as "Title" or "Story Title".
- Story text is plain prose only: no Markdown or formatting symbols.
"""

    def _build_living_world_first_page_fallback(self, request: GenerateStoryRequest, companion: Optional[dict]) -> Dict[str, Any]:
        """Instant local fallback that stays inside the selected Living World.

        This fallback is generic across Story Worlds and must never hardcode
        Ireland, Tír na nÓg, Niamh, Oisín or any first-world identity.
        """
        context = self._resolve_story_world_context(request) or {}
        continuity = (context.get('living_world_continuity') or {}).get('content') or {}
        seed = self._select_living_world_episode_seed(request, context) or {}
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        child = str(request.childName or "the child").strip() or "the child"

        characters = continuity.get('persistent_characters') or {}
        protagonist = ""
        if isinstance(characters, dict) and characters:
            protagonist = str(next(iter(characters.keys())))
        elif isinstance(characters, list) and characters:
            first = characters[0]
            protagonist = str(first.get('name') if isinstance(first, dict) else first)
        if not protagonist:
            anchor_characters = (context.get('anchor') or {}).get('main_characters') or []
            if isinstance(anchor_characters, list) and anchor_characters:
                first = anchor_characters[0]
                protagonist = str(first.get('name') if isinstance(first, dict) else first)
        protagonist = protagonist.strip() or {
            "es": "una guardiana del lugar",
            "fr": "une gardienne du lieu",
            "de": "eine Hüterin dieser Welt",
            "it": "una custode di quel mondo",
        }.get(language_code, "a guardian of the world")

        invitations = {
            "en": f"Snuggle down, {child}, and get nice and cosy. Tonight, a new Story World adventure is ready for you.",
            "es": f"Acurrúcate bien, {child}, y ponte cómodo. Esta noche te espera una nueva aventura en Story Worlds.",
            "fr": f"Installe-toi bien, {child}, et mets-toi à l'aise. Ce soir, une nouvelle aventure de Story Worlds t'attend.",
            "de": f"Kuschel dich ein, {child}, und mach es dir gemütlich. Heute Abend wartet ein neues Story-World-Abenteuer auf dich.",
            "it": f"Rannicchiati bene, {child}, e mettiti comodo. Stasera ti aspetta una nuova avventura di Story Worlds.",
        }
        generic_openings = {
            "en": f"Inside that world, {protagonist} noticed that something familiar had changed and set off to find out why.",
            "es": f"Dentro de aquel mundo, {protagonist} vio que algo conocido había cambiado y salió a descubrir por qué.",
            "fr": f"Dans ce monde, {protagonist} remarqua que quelque chose de familier avait changé et partit découvrir pourquoi.",
            "de": f"In dieser Welt bemerkte {protagonist}, dass sich etwas Vertrautes verändert hatte, und machte sich auf den Weg, den Grund herauszufinden.",
            "it": f"In quel mondo, {protagonist} si accorse che qualcosa di familiare era cambiato e partì per capire il perché.",
        }

        title = str(seed.get('title') or '').strip()
        if language_code != "en" or not title:
            title = {
                "es": "Una aventura en Story Worlds",
                "fr": "Une aventure dans Story Worlds",
                "de": "Ein Abenteuer in Story Worlds",
                "it": "Un'avventura in Story Worlds",
            }.get(language_code, "A Story World Adventure")

        page = (
            f"{invitations.get(language_code, invitations['en'])}\n\n"
            f"{generic_openings.get(language_code, generic_openings['en'])}"
        )
        return {
            'title': title,
            'pages': postprocess_story_pages([page])[:1],
            'companion': companion,
            'expected_pages': self._intended_page_count(request),
            'generation_status': 'partial',
            'generation_fallback_reason': 'living_world_first_page_fallback',
            'first_page_generation_source': 'fallback_living_world_local',
        }

    def _build_living_world_remaining_pages_prompt(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        existing_pages: list[str],
        remaining_page_count: int,
        next_page_number: int,
    ) -> str:
        blocks = self._language_and_character_blocks(request, companion)
        existing_pages_text = "\n\n".join(f"Page {idx + 1}: {page}" for idx, page in enumerate(existing_pages or []))
        final_page_number = next_page_number + remaining_page_count - 1
        is_final = final_page_number >= self._intended_page_count(request)
        role_map = {
            2: (
                "DEEPEN THE PROMISE. Develop the exact Page 1 problem or opportunity. "
                "Introduce only one useful clue, helper, obstacle or world rule. "
                "Give the protagonist a clear next step."
            ),
            3: (
                "FIRST REAL COMPLICATION. Let the first approach partly fail, expose a new difficulty, "
                "or reveal that the problem is not as simple as it looked. "
                "The protagonist must notice, ask, choose or try something that changes what happens next."
            ),
            4: (
                "MIDPOINT TURN. Reveal the strongest clue, hidden motive, surprising truth or world rule so far. "
                "Change the protagonist's understanding or plan. Do not solve the whole problem here."
            ),
            5: (
                "STRONGEST SETBACK. The protagonist acts on what was learned, but meets the hardest obstacle, "
                "failed attempt, difficult choice or reversal. Success should briefly feel uncertain. "
                "Bring back an earlier clue, habit, promise, object, joke or world rule and make it matter."
            ),
            6: (
                "DECISIVE ACTION AND CLIMAX. The protagonist drives the solution using established clues, "
                "relationships, skills, powers, strategy or teamwork. This must be the adventure's peak. "
                "The main problem should be resolved or be visibly and irreversibly resolving by the end."
            ),
            7: (
                "FINAL PAYOFF AND BEDTIME LANDING. If one final action or reveal is still required to complete "
                "the climax, finish it immediately using only established story material. Then show consequence, "
                "relief, one earned callback and a calm settled ending. No new problem, quest, clue, magical rule or sequel hook."
            ),
        }
        ending = (
            "This is the final page. Complete any already-established final resolution immediately, then give the result room to breathe. Do not invent a new solution, cause, character, place, magical rule, task or sequel hook. End exactly with The End."
            if is_final else
            "Do not finish the whole episode prematurely; follow the page role and keep the same central problem."
        )
        return f"""Continue this PillowTales Living World episode. Return only JSON.

LANGUAGE:
- Write only in {blocks['language_name']}.

{self._story_world_prompt_block(request)}

{self._living_world_inherited_quality_rules(request)}

{self._natural_name_pronoun_rules(protect_canon_names=True)}

FIXED EPISODE SPINE:
{self._story_spine_block(request, title, (existing_pages or [''])[0])}

EXISTING PAGES:
{existing_pages_text}

PAGE {next_page_number} ROLE:
- {role_map.get(next_page_number, 'Move the same episode forward.')}

CONTINUATION RULES:
- Write exactly {remaining_page_count} new page(s), Page {next_page_number} through Page {final_page_number}.
- Preserve the protagonist established after the external bedtime invitation on Page 1.
- Treat Page 1's first-paragraph bedtime invitation as external framing, not as part of the episode plot.
- The listening child must NEVER appear, be named, be addressed, or be inserted at any later point.
- Write all ordinary narration, dialogue and non-protected descriptive labels naturally in {blocks['language_name']}. Preserve only protected proper names exactly.
- Continue the selected episode seed and the same concrete world-specific problem.
- Every page must materially use established locations, characters, powers, institutions, creatures or rules from continuity.
- Do not drift into a generic object hunt, magical repair, lost memory, lost wish, shell, ribbon, whisper, shimmer or moral lesson.
- Do not make gentleness or kindness the automatic solution.
- Magic cannot automatically solve the plot; action, intelligence, courage, strategy or teamwork must matter.
{self._living_world_age_style_block(request.age)}
- Keep each sentence focused on one clear action, observation, or spoken idea.
- Follow the Living World story-depth target above. Do not return a synopsis-sized page.
- Use action, dialogue, complication, character behaviour and consequence to create depth; never pad with recap or decorative lore.
- Each page should normally contain 5-7 read-aloud sentences in 2 short paragraphs.
- A command from the protagonist must not end the conflict by itself. If an antagonist, rival or obstacle matters, require a believable action, choice, trick, cost, discovery, reversal or consequence before resolution.
- {ending}

JSON ONLY:
{{"pages":["new page text"]}}
- Return exactly {remaining_page_count} string(s), with no notes or extra keys.
"""

    def _build_first_page_fallback(self, request: GenerateStoryRequest, companion: Optional[dict]) -> Dict[str, Any]:
        if self._is_canon_request(request):
            return self._build_canon_first_page_fallback(request, companion)
        if self._is_folk_adventure_request(request):
            return self._build_living_world_first_page_fallback(request, companion)

        """Fast polished page-1 fallback used only when Gemini is too slow or malformed.

        This must remain instant and local. It protects the Page-1-first
        architecture without making fallback feel like a repeated placeholder.
        Do not call Gemini here and do not generate the full story here.
        """
        child = request.childName or "the child"
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        expected_pages = self._intended_page_count(request)
        theme = self._localized_theme_label(request.theme, language_code) or "magic"
        theme_key = str(request.theme or "").lower().replace("-", "_").replace(" ", "_")
        localized_companion = self._localized_companion(companion, language_code)

        opening_seed = self._select_opening_seed(request)
        opening_sentence = opening_seed.get("sentence") or f"{child} found something unusual just before story time."

        companion_en = ""
        if localized_companion:
            companion_en = f" {localized_companion['name']} came too, keeping the first clue safe."

        # Dynamic English fallback: many combinations, all local/instant.
        # This avoids repeated starts such as Star Signal / Pawprint Parade when
        # Gemini times out, while preserving the same Page-1-first contract.
        english_problem_pool = {
            "dragons": [
                "A soot-smudged postcard said the dragon post office had mixed up every bedtime letter.",
                "A teacup-sized dragon had practised a roar so small that nobody at the mountain market had heard it.",
                "A trail of warm smoke curls pointed toward a dragon hatchery where one egg had started humming at the wrong time.",
            ],
            "space": [
                "The telescope tapped three times, and a message on the lens said the sky train had too many wishes and not enough seats.",
                "A paper comet slid under the door with a note asking for help sorting tomorrow's constellations.",
                "A star map folded itself into a bird and dropped one blinking dot into {child}'s hand.",
            ],
            "animals": [
                "A line of pawprints crossed the floor toward a rabbit who had brought the parade drum but forgotten the first beat.",
                "A hedgehog messenger arrived with a badge on backwards and a list of animals who all wanted to lead at once.",
                "A squirrel in an oversized hat whispered that the garden band had lost the quietest instrument.",
            ],
            "princess": [
                "A paper crown slid from a cushion tower with one blank side waiting for a fair idea.",
                "An invitation from the royal garden said two friends both wanted to carry the first lantern.",
                "A ribbon from the castle parade wriggled free and tied itself into a question mark.",
            ],
            "adventure": [
                "A folded map showed the room, the doorway, and one path that definitely had not been there before.",
                "A brass button rolled from under the bedtime book and stopped beside a drawn arrow.",
                "A small sign appeared on the floorboards saying, 'One helpful traveller needed before sunset.'",
            ],
        }
        generic_problem_pool = [
            f"A folded message marked with a picture from a {theme} place said two friends needed help before the evening settled.",
            f"A crooked thread tied around a small note pointed toward a {theme} problem waiting just beyond the room.",
            f"A tiny sign showed a ribbon pointing out of the door, toward something nobody had noticed before.",
            f"A small visitor had left a question beside the bedtime book, and the question seemed to belong to {child} now.",
            f"A quiet sound came from the doorway, followed by a clue that looked too deliberate to ignore.",
        ]
        english_problem = random.choice(english_problem_pool.get(theme_key, generic_problem_pool)).format(child=child)
        english_actions = [
            f"{child} looked at the clue, asked one careful question, and chose to follow it before the trail disappeared.",
            f"{child} tucked the first clue into a pocket, grinned, and set off to find out where it led.",
            f"{child} noticed the odd detail nobody else had seen and gently opened the way forward.",
            f"{child} touched the clue, took one deep breath, and followed where it pointed.",
        ]
        title_bits = {
            "dragons": ["Dragon Bell", "Teacup Dragon", "Small Roar", "Post Office Dragon"],
            "space": ["Star Map", "Sky Train", "Paper Comet", "Telescope Message"],
            "animals": ["Pawprint Parade", "Garden Band", "Rabbit's Ribbon", "Hedgehog Message"],
            "princess": ["Shared Crown", "Ribbon Parade", "Cushion Castle", "Lantern Walk"],
            "adventure": ["Map Under the Book", "Crooked Thread", "First Clue", "Helpful Path"],
        }
        english_titles = title_bits.get(theme_key, [f"{theme.title()} Promise", "First Clue", "Crooked Thread", "Bedtime Message"])

        english_variant = {
            "title": f"{child} and the {random.choice(english_titles)}",
            "page": f"{opening_sentence} {english_problem} {random.choice(english_actions)}{companion_en}",
        }

        # Non-English fallbacks deliberately use the selected local opening seed
        # so they also vary without adding network calls or touching narration.
        fallback_variants = {
            "en": [english_variant],
            "es": [
                {
                    "title": f"La primera pista de {child}",
                    "page": (
                        f"{opening_sentence} "
                        f"Junto al cuento de dormir apareció un mensaje doblado, con un dibujo de {theme} y un hilo torcido en una esquina. "
                        f"Decía que dos amigos necesitaban ayuda antes de que terminara la tarde. "
                        f"{child} se guardó el hilo en el bolsillo y siguió la primera pista hacia la puerta."
                    ),
                }
            ],
            "fr": [
                {
                    "title": f"Le premier indice de {child}",
                    "page": (
                        f"{opening_sentence} "
                        f"Près du livre du soir attendait un message plié, avec un dessin de {theme} et un fil de travers dans un coin. "
                        f"Il disait que deux amis avaient besoin d'aide avant la fin du soir. "
                        f"{child} glissa le fil dans sa poche et suivit le premier indice vers la porte."
                    ),
                }
            ],
            "de": [
                {
                    "title": f"{child}s erster Hinweis",
                    "page": (
                        f"{opening_sentence} "
                        f"Neben dem Gute-Nacht-Buch lag eine gefaltete Nachricht mit einem Bild von {theme} und einem schiefen Faden an der Ecke. "
                        f"Darin stand, dass zwei Freunde vor dem Abend Hilfe brauchten. "
                        f"{child} steckte den Faden in die Tasche und folgte dem ersten Hinweis zur Tür."
                    ),
                }
            ],
            "it": [
                {
                    "title": f"Il primo indizio di {child}",
                    "page": (
                        f"{opening_sentence} "
                        f"Accanto al libro della sera c'era un messaggio piegato, con un disegno di {theme} e un filo storto legato a un angolo. "
                        f"Diceva che due amici avevano bisogno di aiuto prima che finisse la sera. "
                        f"{child} si mise il filo in tasca e seguì il primo indizio verso la porta."
                    ),
                }
            ],
            "ja": [
                {
                    "title": f"{child}とはじめの手がかり",
                    "page": (
                        f"{opening_sentence} "
                        f"ねる前の絵本のそばに、{theme}の絵がかかれた小さな手紙が置いてありました。 "
                        f"手紙には、夜になる前に二人の友だちを助けてほしいと書いてありました。 "
                        f"{child}は手紙を大切に持ち、最初の手がかりをたどってドアのほうへ進みました。"
                    ),
                }
            ],
            "ar": [
                {
                    "title": f"{child} والدليل الأول",
                    "page": (
                        f"{opening_sentence} "
                        f"وبجوار كتاب ما قبل النوم، ظهرت رسالة صغيرة عليها صورة عن {theme}. "
                        f"قالت الرسالة إن صديقين يحتاجان إلى المساعدة قبل أن يحل المساء. "
                        f"احتفظ {child} بالرسالة بعناية، ثم اتبع الدليل الأول نحو الباب."
                    ),
                }
            ],
        }

        variants = fallback_variants.get(language_code, fallback_variants["en"])
        selected = random.choice(variants)
        pages = postprocess_story_pages([selected["page"]])[:1]
        print(
            f"[PERF] first_page_fallback_selected title={selected['title']!r} "
            f"lang={language_code} theme={theme_key or theme!r} opening_family={opening_seed.get('family')}"
        )
        return {
            'title': selected['title'],
            'pages': pages,
            'companion': companion,
            'expected_pages': expected_pages,
            'generation_status': 'partial',
            'generation_fallback_reason': 'first_page_fallback',
            'first_page_generation_source': 'fallback_local_dynamic',
        }

    def _build_remaining_pages_prompt(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        existing_pages: list[str],
        remaining_page_count: int,
        next_page_number: int,
    ) -> str:
        if self._is_canon_request(request):
            return self._build_canon_remaining_pages_prompt(
                request=request,
                companion=companion,
                title=title,
                existing_pages=existing_pages,
                remaining_page_count=remaining_page_count,
                next_page_number=next_page_number,
            )
        if self._is_folk_adventure_request(request):
            return self._build_living_world_remaining_pages_prompt(
                request=request,
                companion=companion,
                title=title,
                existing_pages=existing_pages,
                remaining_page_count=remaining_page_count,
                next_page_number=next_page_number,
            )

        if self._v8_applies(request):
            _quality.trace_set(request, "prompt_version", "v8")
            return self._build_remaining_pages_prompt_v8(
                request=request,
                companion=companion,
                title=title,
                existing_pages=existing_pages,
                remaining_page_count=remaining_page_count,
                next_page_number=next_page_number,
            )
        if _quality.prompts_v5_enabled() and self._safe_child_age(request.age) >= 3:
            _quality.trace_set(request, "prompt_version", "v5")
            return self._build_remaining_pages_prompt_v5(
                request=request,
                companion=companion,
                title=title,
                existing_pages=existing_pages,
                remaining_page_count=remaining_page_count,
                next_page_number=next_page_number,
            )
        _quality.trace_set(request, "prompt_version", "v4")

        """Build a compact continuation prompt for pages 2+.

        The continuation prompt is intentionally simpler than earlier Phase 11
        versions. It keeps the working story structure but forces child-level
        language, character-first fun, and real page length.
        """
        blocks = self._language_and_character_blocks(request, companion)
        age_rules = self._first_page_age_prompt_rules(request.age)
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        native_editorial_block = self._bedtime_native_editorial_block(language_code)
        existing_pages_text = "\n\n".join(
            f"Page {idx + 1}: {page}" for idx, page in enumerate(existing_pages or [])
        )
        story_world_block = self._story_world_prompt_block(request)
        story_spine = self._story_spine_block(
            request=request,
            title=title,
            first_page=(existing_pages or [""])[0],
        )
        final_page_number = next_page_number + remaining_page_count - 1
        intended_final_page = self._intended_page_count(request)
        bedtime_budget = self._standard_bedtime_page_budget(
            request.age,
            next_page_number,
            request.storyLanguageCode,
        )
        page_role = self._very_young_bedtime_page_role(request.age, next_page_number)
        very_young_override = self._very_young_bedtime_override(request.age)
        includes_final_page = next_page_number <= intended_final_page <= final_page_number
        if includes_final_page:
            ending_job = f"""FINAL PAGE MODE — THIS STORY ENDS NOW:
- You are writing ONLY the ending of the story shown above.
- Do not continue the adventure as though another page follows.
- Everything must stay in tune with this story's existing goal, characters, setting, humour, promises, and magical rules.
- Resolve what Pages 1-6 actually set up. Do not replace it with a generic celebration or bedtime paragraph.
- The final page should move through: resolution, brief story-specific afterglow, safe settling, final image.
- Do not add a new character, named friend, place, task, object, clue, problem, secret, or surprise.
- Do not summarise the ending with "felt brave", "felt proud", "felt like the bravest", or similar wording.
- The final story sentence must be a concrete image, action, sound, or callback from Pages 1-6.
- The page must feel complete even before the words The End.
- Finish with exactly: The End.

{self._ending_engine_rules()}"""
        elif next_page_number == intended_final_page - 1:
            ending_job = """PENULTIMATE PAGE — PAGE 6:
- This is the final challenge and only one page will remain.
- Bring the main problem to its decisive moment and begin resolving it here.
- Do not introduce a new character, location, subplot, mystery, magical rule, or second problem.
- Do not stretch the same activity across Page 6 and Page 7.
- Leave Page 7 to show the completed result, emotional payoff, callback, and safe closing.
"""
        else:
            ending_job = """NOT THE FINAL PAGE:
- Do not resolve the whole story yet.
- Progress the main problem and leave one clear, bedtime-safe reason to continue.
- Do not introduce a new subplot, unrelated mystery, or premature return-home ending.
"""

        story_identity_line = (
            "Story identity: selected Story World + selected folklore source. Ignore the parent's generic theme."
            if self._is_folk_adventure_request(request)
            else f"Theme: {blocks['effective_theme']}"
        )
        bedtime_progression_block = (
            self._bedtime_narrative_progression_rules()
            if not self._is_canon_request(request) and not self._is_folk_adventure_request(request)
            else ""
        )

        folk_adventure_continuity = (
            """FOLK ADVENTURE CONTINUITY — NON-NEGOTIABLE:
- Keep the same selected folklore source dependency established on Page 1.
- Every major development must remain connected to that source's place, consequence, untold space, protected fact, or compatible character role.
- Do not drift into a generic fantasy mission that could be moved to another country by renaming places.
- Prefer the supplied Story World landscape, customs, creatures, objects, atmosphere, places, relationships and folklore consequences over generic fantasy inventions.
- Do not invent a missing, forgotten, secret, corrected, repaired, recovered, or alternative part of the source legend.
- Do not rewrite, prevent, reverse, repair, complete, restore, or replace any protected canonical event or outcome.
- The child solves only the separate NEW mission and is never responsible for making canon happen correctly.
- If a generic creative rule conflicts with Story World authenticity or the source contract, the Story World material and source contract win.
- Preserve protected cultural names exactly.
"""
            if self._is_folk_adventure_request(request)
            else ""
        )

        return f"""Continue this bedtime story from the existing pages.

LANGUAGE:
- Write ONLY in {blocks['language_name']}.
- Do not mix languages.
- Use natural read-aloud bedtime language.
- Sound like a relaxed, funny, warm children's storyteller who knows how to hold a child's attention, not an AI.
{native_editorial_block}

STORY FACTS:
- Title: {title}
- Child: {request.childName}
- Internal reading age: {request.age}. Use it only for writing calibration; never state the numerical age in story prose.
- {story_identity_line}
- Moral: {request.moral}

{story_world_block}

{folk_adventure_continuity}

{story_spine}
{self._children_author_voice_rules() if not self._is_folk_adventure_request(request) else ''}
{self._standard_bedtime_elite_quality_rules(request) if not self._is_folk_adventure_request(request) else ''}
EXISTING PAGES:
{existing_pages_text}

AGE LOCK:
{age_rules}
- Keep every page suitable for the internal reading age {request.age}, but never mention that number in the story itself.
- For age 6 and under, use short plain sentences and everyday words.
- Do not use adult, poetic, cinematic, symbolic, or fantasy-novel language.
- If a sentence sounds impressive, simplify it.

STORY FLOW:
{self._bedtime_story_flow_essentials()}
{bedtime_progression_block}

{self._natural_read_aloud_cadence_rules()}

{self._natural_name_pronoun_rules()}

{self._bedtime_prose_polish_essentials()}

CURRENT PAGE ROLE — NON-NEGOTIABLE:
{page_role}

CONTINUATION JOB:
- Write exactly {remaining_page_count} new pages: Page {next_page_number} through Page {final_page_number}.
- Continue from the latest existing page. Do not recap or contradict it.
- Keep one main story idea visible.
- Each page must clearly move the story forward. It may arrive somewhere, reveal something, test an idea, force a choice, create a setback, solve part of the problem, or settle after the result. These are examples, not a fixed sequence.
- Every page should include something a child can picture or remember.
- Pages before the resolution should end with a small reason to keep listening: a clue, choice, surprise, funny complication, or clear next step.
- Do not use frightening danger or an unresolved cliffhanger.
- Do not let several pages only search, wait, look around, or explain. Something must change on every page.
- Compare the last two existing pages before writing. If they use the same type of scene, this page MUST break that pattern rather than repeat it a third time.
- Use short dialogue, action, and funny behaviour rather than narrator explanation.
- Harmless silliness is allowed if it helps the story.
- Include at least one memorable magical detail that affects the story.
- Include at least one warm funny or surprising moment that changes what happens next.
- The child must help drive the solution.
- Helpers may guide, misunderstand, or make funny mistakes, but they must not solve everything.
- Bring back one earlier detail when it becomes useful or emotionally meaningful.
- Show the moral through action. Do not repeat it after each scene, lecture, or write "learned that".

ENDING JOB FOR THIS BATCH:
{ending_job}

{very_young_override}

STRICT LANGUAGE CLEANUP:
- Avoid overusing: tiny, little, small, soft, gentle, golden, silver, shimmering, glowing, sparkling, moonlit, sleepy, softly, slowly.
- Do not describe the child as little, small, tiny, young, or physically childlike.
- Do not write phrases like small hands, little feet, little girl, little boy, or young explorer.
- Refer to the child by name or pronouns.
- Avoid advanced words unless they are truly age-suitable.
- Avoid repeated sentence patterns such as the child looked, the child walked, the child found on every page.

PAGE LENGTH:
- Each continuation page must be a real story page, not a caption or summary.
- For Page {next_page_number}, aim for {bedtime_budget['target_min']}-{bedtime_budget['target_max']} {bedtime_budget['unit_label']}.
- HARD MAXIMUM for this page: {bedtime_budget['hard_max'] if bedtime_budget['hard_max'] is not None else 'follow the existing age-appropriate character guidance'} {bedtime_budget['unit_label'] if bedtime_budget['hard_max'] is not None else ''}.
- Keep the seven pages reasonably balanced. If this page approaches its maximum, remove repetition or unnecessary description before removing plot progression, character development, humour, complication, discovery, or emotional meaning.
- Do not shrink a developing scene into a thin summary merely to stay concise. Let meaningful action and consequences unfold naturally within the page budget.
- Never return a single-sentence page.
- For Age 0: use 2-5 tiny read-aloud sentences and 1-2 short paragraphs.
- For Age 1: use 3-6 very short read-aloud sentences and 1-2 short paragraphs.
- For Age 2: use 3-6 short read-aloud sentences and 1-2 short paragraphs.
- For Age 3+: use about 5-7 read-aloud sentences in natural story paragraphs, normally 2-3. Paragraph boundaries must follow a real change of action, focus, speaker, or emotional beat.
- Never split dialogue from its short attribution or immediately attached reaction/action just to create another paragraph. If a line would read awkwardly aloud because a tag such as "she whispered", "he said", "Emily asked", or an equivalent is stranded at the start of a paragraph, keep that beat together instead.
- Final page may be slightly shorter if complete, satisfying, and naturally settled.

COMPANION:
- {blocks['companion_line']}

CHARACTERS:
- {blocks['character_instruction']}

OUTPUT FORMAT STRICT:
Return ONLY valid JSON:
{{{{"pages":["new page text","new page text"]}}}}
- The pages array must contain exactly {remaining_page_count} strings.
- No markdown, notes, explanations, or extra keys. Story strings must be plain prose with no asterisks, underscores, headings, bullets, backticks, or formatting notation.
- Silently check that every page progresses the story and feels fun, warm, and age-appropriate.
"""

    def _v8_rules_text(self, request: GenerateStoryRequest) -> str:
        """Every v8 writing rule, each once: design, language, voice, adventure, story rules, tropes, comfort."""
        age = self._safe_child_age(request.age)
        comfort = _quality.comfort_theme_block(request)
        text = (
            _v8mod.design_block(age) + "\n\n"
            + _v8mod.language_block(age, self._age_vocabulary_block(request.age)) + "\n"
            + _v8mod.voice_block(age) + "\n\n"
            + _v8mod.peril_block(age) + "\n\n"
            + _v8mod.story_rules_block(request, self._moral_requested(request), request.moral) + "\n\n"
            + _v8mod.trope_bans() + "\n"
            + ("\n" + _quality.pronoun_block(request) if _quality.pronoun_block(request) else "")
            + ("\n" + comfort + "\n" if comfort else "")
        )
        _quality.get_trace(request).setdefault("rules", {}).setdefault("v8_rules", _quality.fingerprint(text))
        return text

    def _v8_plot_shape(self, request: GenerateStoryRequest) -> Optional[str]:
        state = _quality.get_state(request)
        plan = state.get("plan") if isinstance(state.get("plan"), dict) else {}
        for value in ((plan or {}).get("plot_shape"), (state.get("v8_outline") or {}).get("plot_shape")):
            if str(value or "") in _quality._PLOT_SHAPE_TEXT:
                return str(value)
        return None

    def _build_remaining_pages_prompt_v8(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        existing_pages: list[str],
        remaining_page_count: int,
        next_page_number: int,
    ) -> str:
        """v8 continuation prompt (BEDTIME_V8=1): the same contract as v5 (spine + plan, budget, output),
        with every rule stated once, a page map from the plot shape, and the v8 ending."""
        blocks = self._language_and_character_blocks(request, companion)
        age = self._safe_child_age(request.age)
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        existing_pages_text = "\n\n".join(f"Page {i + 1}: {page}" for i, page in enumerate(existing_pages or []))
        story_spine = self._story_spine_block(request=request, title=title, first_page=(existing_pages or [""])[0])
        final_page_number = next_page_number + remaining_page_count - 1
        intended_final_page = self._intended_page_count(request)
        budget = self._standard_bedtime_page_budget(request.age, next_page_number, request.storyLanguageCode)
        includes_final_page = next_page_number <= intended_final_page <= final_page_number
        if includes_final_page:
            ending = _v8mod.ending_block(intended_final_page)
        elif final_page_number == intended_final_page - 1:
            ending = (_v8mod.ending_block(intended_final_page).split("\n- Page " + str(intended_final_page) + ":")[0]
                      + (f"\n- Leave Page {intended_final_page} for the big moment." if _v8mod.v8g_enabled()
                         else f"\n- Leave Page {intended_final_page} for the happy result only."))
        else:
            ending = _v8mod.NOT_FINAL_BLOCK
        page_map = _v8mod.page_map_block(self._v8_plot_shape(request), age, range(next_page_number, final_page_number + 1))
        hard_max = (
            f"{budget['hard_max']} {budget['unit_label']}" if budget['hard_max'] is not None
            else "follow the existing age-appropriate character guidance"
        )
        pages_word = "page" if remaining_page_count == 1 else "pages"
        moral_fact = f"- Moral (private): {request.moral}\n" if self._moral_requested(request) else ""
        return f"""Continue this PillowTales story from the existing pages.

LANGUAGE:
- Write ONLY in {blocks['language_name']}; do not mix languages.
{self._bedtime_native_editorial_block(language_code)}

STORY FACTS:
- Title: {title}
- Child: {request.childName}
- Theme: {blocks['effective_theme']}
{moral_fact}
{story_spine}
EXISTING PAGES:
{existing_pages_text}

{self._v8_rules_text(request)}
{page_map}

{ending}

THIS JOB:
- Write exactly {remaining_page_count} new {pages_word}: Page {next_page_number} through Page {final_page_number}, continuing from the latest page without recapping or contradicting it.

PAGE LENGTH:
- For {("each page" if remaining_page_count > 1 else "Page " + str(next_page_number))}, aim for {budget['target_min']}-{budget['target_max']} {budget['unit_label']}. HARD MAXIMUM: {hard_max}.
- About 5-7 read-aloud sentences in natural paragraphs (normally 2-3). Near the maximum, cut description before events, humour or character. Never a single-sentence page; the final page may be a little shorter.

COMPANION:
- {blocks['companion_line']}

CHARACTERS:
- {blocks['character_instruction']}

OUTPUT FORMAT STRICT:
Return ONLY valid JSON:
{{"pages":["new page text","new page text"]}}
- The pages array must contain exactly {remaining_page_count} strings.
- No markdown, notes, explanations, or extra keys.
"""

    def _build_remaining_pages_prompt_v5(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        existing_pages: list[str],
        remaining_page_count: int,
        next_page_number: int,
    ) -> str:
        """v5 continuation prompt for standard Bedtime Stories, ages 3+ (2026-11-10).

        Same story spine, locked plan, forward-progression rules, page roles,
        ending engine, page budget and output contract as v4. Differences:
        - the seven overlapping style blocks are merged into one craft list,
          each rule stated once (about a third shorter);
        - bedtime-safe stakes are defined instead of "never frightening" alone;
        - magic is required where it matters, not on every page;
        - Pages 2-7 get their own age calibration, not the Page 1 rules;
        - the JSON example uses valid single braces.
        Switch off with BEDTIME_PROMPTS_V5=0 to return to v4 exactly.
        """
        blocks = self._language_and_character_blocks(request, companion)
        age = self._safe_child_age(request.age)
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        native_editorial_block = self._bedtime_native_editorial_block(language_code)
        existing_pages_text = "\n\n".join(
            f"Page {idx + 1}: {page}" for idx, page in enumerate(existing_pages or [])
        )
        story_spine = self._story_spine_block(
            request=request,
            title=title,
            first_page=(existing_pages or [""])[0],
        )
        final_page_number = next_page_number + remaining_page_count - 1
        intended_final_page = self._intended_page_count(request)
        bedtime_budget = self._standard_bedtime_page_budget(
            request.age,
            next_page_number,
            request.storyLanguageCode,
        )
        if remaining_page_count > 1:
            # Multi-page draft: give every page its own role.
            page_role = "\n\n".join(
                _quality.v5_page_role(self._very_young_bedtime_page_role(request.age, n))
                for n in range(next_page_number, final_page_number + 1)
            )
        else:
            page_role = _quality.v5_page_role(self._very_young_bedtime_page_role(request.age, next_page_number))
        very_young_override = self._very_young_bedtime_override(request.age)
        includes_final_page = next_page_number <= intended_final_page <= final_page_number
        if includes_final_page and remaining_page_count > 1:
            ending_job = f"""THIS BATCH CONTAINS THE WHOLE REST OF THE STORY:
- Write Pages {next_page_number}-{final_page_number} as one continuous, well-paced story. Follow the locked plan beat for every page.
- Page {intended_final_page - 1} brings the main problem to its decisive moment and resolves it through the child's own action.
- Page {intended_final_page} is the ending only: resolution result, brief story-specific afterglow, safe settling, final image.
- On the final page, do not add a new character, named friend, place, task, object, clue, problem, secret, or surprise.
- The final story sentence must be a concrete image, action, sound, or callback from earlier pages.
- Finish the final page with exactly: The End.

{self._ending_engine_rules()}"""
        elif includes_final_page:
            ending_job = f"""FINAL PAGE MODE — THIS STORY ENDS NOW:
- You are writing ONLY the ending of the story shown above.
- Do not continue the adventure as though another page follows.
- Everything must stay in tune with this story's existing goal, characters, setting, humour, promises, and magical rules.
- Resolve what Pages 1-6 actually set up. Do not replace it with a generic celebration or bedtime paragraph.
- The final page should move through: resolution, brief story-specific afterglow, safe settling, final image.
- Do not add a new character, named friend, place, task, object, clue, problem, secret, or surprise.
- Do not summarise the ending with "felt brave", "felt proud", "felt like the bravest", or similar wording.
- The final story sentence must be a concrete image, action, sound, or callback from Pages 1-6.
- The page must feel complete even before the words The End.
- Finish with exactly: The End.

{self._ending_engine_rules()}"""
        elif next_page_number == intended_final_page - 1:
            ending_job = """PENULTIMATE PAGE — PAGE 6:
- This is the final challenge and only one page will remain.
- Bring the main problem to its decisive moment and resolve it here through the child's own action.
- Do not introduce a new character, location, subplot, mystery, magical rule, or second problem.
- Do not stretch the same activity across Page 6 and Page 7.
- Leave Page 7 to show the completed result, emotional payoff, callback, and safe closing.
"""
        else:
            ending_job = """NOT THE FINAL PAGE:
- Do not resolve the whole story yet.
- Progress the main problem and leave one clear, bedtime-safe reason to continue.
- Do not introduce a new subplot, unrelated mystery, or premature return-home ending.
"""
        craft_block = _quality.v5_craft_block(self._moral_requested(request), request.moral) + _quality.extra_page_rules(request)
        trace_rules = _quality.get_trace(request).setdefault("rules", {})
        trace_rules.setdefault("v5_craft", _quality.fingerprint(craft_block))
        hard_max = (
            f"{bedtime_budget['hard_max']} {bedtime_budget['unit_label']}"
            if bedtime_budget['hard_max'] is not None
            else "follow the existing age-appropriate character guidance"
        )

        return f"""Continue this bedtime story from the existing pages.

LANGUAGE:
- Write ONLY in {blocks['language_name']}.
- Do not mix languages.
- Use natural read-aloud bedtime language.
{native_editorial_block}

STORY FACTS:
- Title: {title}
- Child: {request.childName}
- Internal reading age: {request.age} (writing calibration only).
- Theme: {blocks['effective_theme']}
- Moral: {request.moral}

{story_spine}
EXISTING PAGES:
{existing_pages_text}

{self._oxford_inspired_age_profile_block(request.age)}
{self._age_vocabulary_block(request.age)}

{craft_block}
{self._bedtime_narrative_progression_rules()}

CURRENT PAGE ROLE — NON-NEGOTIABLE:
{page_role}

{_quality.v5_continuation_job(remaining_page_count, next_page_number, final_page_number)}
ENDING JOB FOR THIS BATCH:
{ending_job}

{very_young_override}

PAGE LENGTH:
- Each continuation page must be a real story page, not a caption or summary.
- For {("each page" if remaining_page_count > 1 else "Page " + str(next_page_number))}, aim for {bedtime_budget['target_min']}-{bedtime_budget['target_max']} {bedtime_budget['unit_label']}. HARD MAXIMUM: {hard_max}.
- If the page approaches its maximum, remove repetition or unnecessary description before removing plot progression, character, humour, complication, discovery or emotional meaning. Do not shrink a developing scene into a thin summary.
- Use about 5-7 read-aloud sentences in natural paragraphs, normally 2-3, split where the action, focus, speaker or emotional beat changes. Never return a single-sentence page.
- The final page may be slightly shorter if complete, satisfying and naturally settled.

COMPANION:
- {blocks['companion_line']}

CHARACTERS:
- {blocks['character_instruction']}

OUTPUT FORMAT STRICT:
Return ONLY valid JSON:
{{"pages":["new page text","new page text"]}}
- The pages array must contain exactly {remaining_page_count} strings.
- No markdown, notes, explanations, or extra keys.
- Silently check that every page progresses the story and feels fun, warm, and age-appropriate.
"""

    def _log_gemini_response_metadata(self, label: str, response: Any) -> None:
        """Best-effort diagnostics for Gemini responses.

        This is logging only. It does not change story generation, parsing,
        narration, polling, subscriptions, Parent Voice, or reader behaviour.
        """
        try:
            candidates = getattr(response, "candidates", None) or []
            finish_reasons: list[str] = []
            for candidate in candidates:
                reason = getattr(candidate, "finish_reason", None)
                if reason is not None:
                    finish_reasons.append(str(reason))

            usage = getattr(response, "usage_metadata", None)
            usage_parts: list[str] = []
            if usage is not None:
                for attr in (
                    "prompt_token_count",
                    "candidates_token_count",
                    "total_token_count",
                    "thoughts_token_count",
                ):
                    value = getattr(usage, attr, None)
                    if value is not None:
                        usage_parts.append(f"{attr}={value}")

            text = getattr(response, "text", None)
            text_len = len(text) if isinstance(text, str) else 0
            print(
                f"[PERF] {label}_metadata candidates={len(candidates)} "
                f"finish_reasons={finish_reasons or 'unknown'} "
                f"text_chars={text_len} usage={' '.join(usage_parts) if usage_parts else 'unknown'}"
            )
        except Exception as log_exc:
            print(f"[PERF] {label}_metadata_log_failed error={str(log_exc)[:200]}")

    def _log_gemini_text_preview(self, label: str, response_text: Any) -> None:
        """Log a short escaped preview when parsing fails.

        The preview is capped to avoid dumping full story content or excessive
        logs. It is only intended to diagnose truncated JSON.
        """
        if not isinstance(response_text, str):
            print(f"[PERF] {label}_raw_preview unavailable type={type(response_text).__name__}")
            return
        preview = response_text[:300].replace("\n", "\\n").replace("\r", "\\r")
        print(f"[PERF] {label}_raw_preview chars={len(response_text)} preview={preview!r}")

    @staticmethod
    def _flatten_canon_text(value: Any) -> list[str]:
        """Return readable strings from nested Canon record values."""
        if value in (None, "", [], {}):
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, dict):
            preferred = []
            for key in ("name", "title", "label", "character", "location", "event", "scene", "description", "summary"):
                if key in value:
                    preferred.extend(StoryService._flatten_canon_text(value.get(key)))
            if preferred:
                return preferred
            flattened: list[str] = []
            for item in value.values():
                flattened.extend(StoryService._flatten_canon_text(item))
            return flattened
        if isinstance(value, (list, tuple, set)):
            flattened: list[str] = []
            for item in value:
                flattened.extend(StoryService._flatten_canon_text(item))
            return flattened
        return [str(value).strip()]

    def _canon_page_one_terms(self, request: GenerateStoryRequest) -> list[str]:
        """Extract language-matched Canon anchors for the lightweight Page 1 guard.

        The authoritative Canon contract remains the source of truth. For a
        translated story, the repository already attaches the published story
        translation to the selected Canon anchor; those translated catalogue
        fields are added as matching anchors so Arabic/Japanese prose is not
        rejected merely because its script differs from the base Canon record.
        """
        contract = self._canon_contract(request)
        source_values = [
            contract.get("characters"),
            contract.get("locations"),
            (contract.get("required_scenes") or [])[:1] if isinstance(contract.get("required_scenes"), list) else contract.get("required_scenes"),
            (contract.get("required_events") or [])[:1] if isinstance(contract.get("required_events"), list) else contract.get("required_events"),
        ]

        language = str(request.storyLanguageCode or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        context = self._resolve_story_world_context(request)
        anchor = (context or {}).get("anchor") or {}
        translation = anchor.get("_story_translation") if isinstance(anchor, dict) else None
        if language != "en" and isinstance(translation, dict):
            source_values.extend([
                translation.get("title"),
                translation.get("subtitle"),
                translation.get("summary"),
            ])

        stopwords = {
            "about", "after", "again", "before", "being", "between", "child", "during",
            "first", "from", "into", "legend", "place", "scene", "story", "their", "there",
            "these", "they", "this", "through", "where", "which", "while", "with",
        }
        arabic_stopwords = {
            "التي", "الذي", "هذه", "هذا", "ذلك", "هناك", "كانت", "كان", "بعد", "قبل",
            "عندما", "حيث", "حول", "قصة", "حكاية", "إلى", "على", "من", "في", "مع",
        }
        terms: list[str] = []

        def add_term(term: str) -> None:
            candidate = str(term or "").strip()
            if candidate and candidate not in terms:
                terms.append(candidate)

        for text in self._flatten_canon_text(source_values):
            cleaned = re.sub(r"\s+", " ", text).strip(" -:;,.،؛。！？؟\n\t")
            if 3 <= len(cleaned) <= 80:
                add_term(cleaned)

            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž’'-]{4,}", cleaned):
                normalized = token.strip("’'-").lower()
                if normalized and normalized not in stopwords:
                    add_term(token)

            if language == "ar":
                for token in re.findall(r"[\u0600-\u06FF]{3,}", cleaned):
                    normalized = token.strip("ـ").lower()
                    if normalized and normalized not in arabic_stopwords:
                        add_term(token)
            elif language == "ja":
                # Prefer compact script runs that are likely to carry names or
                # distinctive title/summary concepts; avoid treating an entire
                # unspaced Japanese sentence as one required phrase.
                for token in re.findall(r"[\u30a0-\u30ff]{2,12}|[\u3400-\u9fff々]{2,8}|[\u3040-\u309f]{3,10}", cleaned):
                    add_term(token)

        return terms[:60]

    @staticmethod
    def _canon_instruction_leak_reason(text: Any) -> Optional[str]:
        """Return a rejection reason if child-facing Canon prose exposes control text.

        This is deliberately narrow and Canon-only. It does not rewrite prose,
        add model calls, wait for later pages, or touch narration. It simply
        prevents editorial/prompt language from being published as story text.
        """
        candidate = re.sub(r"\s+", " ", str(text or "")).strip().lower()
        if not candidate:
            return None

        leaked_phrases = (
            "canonical characters",
            "canonical events",
            "canonical setting",
            "canon characters",
            "canon events",
            "canon setting",
            "canon source of truth",
            "source of truth",
            "canon authority rules",
            "canon layering rule",
            "required canonical event",
            "required canonical events",
            "required event order",
            "generation rules",
            "generation_rule",
            "editorial and cultural boundaries",
            "story world dna",
            "prompt pack",
            "return only json",
            "json only",
            "do not invent",
            "the story continues only with its canonical",
        )
        for phrase in leaked_phrases:
            if phrase in candidate:
                return f"canon_instruction_leak:{phrase.replace(' ', '_')}"
        return None

    def _validate_canon_first_page(self, request: GenerateStoryRequest, story_data: dict) -> tuple[bool, str]:
        """Reject a thin or source-disconnected Canon Page 1 locally.

        For Japanese/Arabic, never require an English Canon substring when the
        catalogue has no published source-scene anchors in the requested script.
        That cross-script requirement caused valid Japanese Canon openings to
        fail closed even though Gemini had generated the correct Tara/Aillen
        scene. In that no-native-anchor case, the exact canonical title plus
        the existing shape guards remain the local identity check; the full
        Canon contract still governs generation and later semantic review.
        """
        pages = self._sanitize_generated_pages(postprocess_story_pages(story_data.get("pages", [])))[:1]
        if not pages:
            return False, "canon_page_1_missing"
        page = pages[0].strip()
        leak_reason = self._canon_instruction_leak_reason(page)
        if leak_reason:
            return False, leak_reason

        language = str(request.storyLanguageCode or "en").strip().lower().replace("_", "-").split("-", 1)[0]
        content_units = self._story_text_units(page, language)
        sentence_count = self._count_story_sentences(page)
        child_age = self._safe_child_age(request.age)
        minimum_units, unit_label = self._first_page_minimum_units(child_age, language)
        minimum_sentences = 3 if child_age <= 5 else 4

        # Canon Page 1 pacing/shape is a quality preference, not Canon identity.
        # Do not turn a valid source-connected opening into a user-facing 503
        # merely because Gemini used fewer words/sentences than preferred.
        # Hard Canon guards below (instruction leak, exact title, source scene,
        # listener-frame/source identity) remain fail-closed.
        if content_units < minimum_units:
            print(
                f"[PERF] canon_page_1_soft_pacing_warning "
                f"reason=too_short units={content_units} "
                f"preferred_min={minimum_units} unit={unit_label}"
            )
        if sentence_count < minimum_sentences:
            print(
                f"[PERF] canon_page_1_soft_pacing_warning "
                f"reason=too_few_sentences sentences={sentence_count} "
                f"preferred_min={minimum_sentences}"
            )

        contract = self._canon_contract(request)
        expected_title = str(contract.get("title") or "").strip()
        returned_title = str(story_data.get("title") or "").strip()
        if expected_title and returned_title != expected_title:
            return False, "canon_page_1_title_mismatch"

        lower = page.lower()
        frame_markers = (
            "settled into bed", "settled in bed", "closed their eyes", "closed his eyes",
            "closed her eyes", "listened to the story", "began to listen", "bedtime story",
            "once upon a time",
        )
        source_terms = self._canon_page_one_terms(request)
        candidate_terms = [term for term in source_terms if len(term.strip()) >= 4]

        # For Japanese and Arabic, prefer anchors written in the requested
        # script. An English fallback catalogue row must not make a correct
        # translated scene impossible to validate locally.
        if language == "ja":
            native_terms = [
                term for term in candidate_terms
                if re.search(r'[\u3040-\u30ff\u3400-\u9fff]', term)
            ]
        elif language == "ar":
            native_terms = [
                term for term in candidate_terms
                if re.search(r'[\u0600-\u06ff]', term)
            ]
        else:
            native_terms = candidate_terms

        terms_to_match = native_terms or candidate_terms
        source_present = any(term.lower() in lower for term in terms_to_match)
        frame_present = any(marker in lower for marker in frame_markers)

        if source_terms and not source_present:
            if language in {"ja", "ar"} and not native_terms:
                # No same-script source anchors exist in the selected catalogue
                # translation. Do not fail a valid translated Canon scene solely
                # because the authoritative record is stored in another script.
                print(
                    f"[PERF] canon_page_1_cross_script_source_guard_fallback "
                    f"lang={language} title={expected_title!r}"
                )
            else:
                return False, "canon_page_1_missing_source_scene"

        if frame_present and content_units < minimum_units + (12 if unit_label == "words" else 18) and not source_present:
            return False, "canon_page_1_only_child_frame"
        return True, "ok"

    def _validate_folk_adventure_first_page(
        self,
        request: GenerateStoryRequest,
        story_data: dict,
    ) -> tuple[bool, str]:
        """Reject a generic Story World Page 1 that lacks source dependency."""
        pages = self._sanitize_generated_pages(postprocess_story_pages(story_data.get("pages", [])))[:1]
        if not pages:
            return False, "folk_adventure_page_1_missing"
        page = pages[0].strip()
        child_age = self._safe_child_age(request.age)
        minimum_words = 28 if child_age <= 5 else 38 if child_age <= 8 else 48
        if len(page.split()) < minimum_words:
            return False, f"folk_adventure_page_1_too_short_{len(page.split())}_words"
        if self._count_story_sentences(page) < (3 if child_age <= 5 else 4):
            return False, "folk_adventure_page_1_too_few_sentences"

        contract = self._folk_adventure_contract(request)
        anchor_terms: list[str] = []
        for value in (
            contract.get("source_title"),
            contract.get("characters"),
            contract.get("locations"),
            contract.get("protected_facts"),
            contract.get("valid_entry_points"),
            contract.get("expandable_consequences"),
        ):
            anchor_terms.extend(self._flatten_canon_text(value))

        lower = page.lower()
        distinctive_terms: list[str] = []
        for raw in anchor_terms:
            cleaned = re.sub(r"\s+", " ", str(raw or "")).strip()
            if not cleaned:
                continue
            if 4 <= len(cleaned) <= 100:
                distinctive_terms.append(cleaned.lower())
            for token in re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-ž’'-]{4,}", cleaned):
                distinctive_terms.append(token.lower().strip("’'-"))

        source_present = any(term and term in lower for term in distinctive_terms[:80])
        if distinctive_terms and not source_present:
            return False, "folk_adventure_page_1_missing_source_dependency"

        return True, "ok"

    def _best_of_applies(self, request: GenerateStoryRequest) -> bool:
        return (
            bool(self.model)
            and _quality.prompts_v5_enabled()
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
            and self._safe_child_age(request.age) >= 3
        )

    async def _first_page_best_of(
        self,
        request: GenerateStoryRequest,
        prompt: str,
        response_schema: dict,
        soft_limit_seconds: float,
    ) -> Dict[str, Any]:
        """Best-of-N Page 1 (2026-11-10): N candidates with different hook types,
        written in parallel; a fast judge picks one and writes notes for the plan.

        Falls back to the single-candidate path when switched off
        (BEDTIME_PAGE1_CANDIDATES=1) and to the first finished candidate if the
        judge is slow or fails. Never waits longer than the existing soft limit
        plus a few seconds for slower candidates.
        """
        count = _quality.page1_candidate_count() if self._best_of_applies(request) else 1
        if count <= 1:
            return await self._generate_first_page_response_with_retry(
                request=request, prompt=prompt, response_schema=response_schema,
                soft_limit_seconds=soft_limit_seconds,
            )
        t_start = time.time()
        history = self._recent_story_history(request)
        hooks = _quality.choose_hooks(count, history.get("hooks") or [])
        # Each candidate also starts from a different opening world (same theme), so the judge
        # chooses between genuinely different stories, not three versions of one first sentence.
        state = _quality.get_state(request)
        base_seed = state.get("opening_seed") if isinstance(state.get("opening_seed"), dict) else None
        seeds: list[Optional[dict]] = [base_seed] * len(hooks)
        prompts = [prompt] * len(hooks)
        quoted = f'"{base_seed["sentence"]}"' if base_seed and base_seed.get("sentence") else None
        if quoted and quoted in prompt:
            alternates = self._alternate_opening_seeds(request, len(hooks) - 1, {base_seed.get("family")})
            for index, alt in enumerate(alternates, start=1):
                seeds[index] = alt
                prompts[index] = prompt.replace(quoted, f'"{alt["sentence"]}"').replace(
                    f"'{base_seed.get('family')}'", f"'{alt['family']}'"
                )
        v8 = self._v8_applies(request)
        shapes: list[Optional[str]] = [None] * len(hooks)
        if v8:
            # v8: each candidate is a different whole story: its own hook, opening world and plot shape.
            options = list(state.get("v8_shape_options") or [])
            age_now = self._safe_child_age(request.age)
            for index in range(len(hooks)):
                if options:
                    shapes[index] = options[index % len(options)]
                    if index % len(options):
                        prompts[index] = prompts[index].replace(
                            _v8mod.shape_line(options[0], age_now), _v8mod.shape_line(shapes[index], age_now), 1)
            candidate_prompts = [_v8mod.inject_hook(prompts[index], hook) for index, hook in enumerate(hooks)]
        else:
            candidate_prompts = [
                _quality.inject_hook(prompts[index], hook) + _quality.story_craft_v7(request) + (
                    ("\n\n" + _quality.comfort_theme_block(request)) if _quality.comfort_theme_block(request) else "")
                for index, hook in enumerate(hooks)
            ]
        tasks = [
            asyncio.ensure_future(self._generate_first_page_response_with_retry(
                request=request, prompt=candidate_prompts[index],
                response_schema=response_schema, soft_limit_seconds=soft_limit_seconds,
            ))
            for index, hook in enumerate(hooks)
        ]
        done, pending = await asyncio.wait(tasks, timeout=soft_limit_seconds, return_when=asyncio.FIRST_COMPLETED)
        if pending:
            more_done, pending = await asyncio.wait(pending, timeout=_quality.PAGE1_EXTRA_WAIT_SECONDS)
            done |= more_done
        for task in pending:
            task.cancel()
        candidates: list[Dict[str, Any]] = []
        last_exc: Optional[BaseException] = None
        for index, task in enumerate(tasks):
            if task in done and not task.cancelled():
                exc = task.exception()
                if exc is None:
                    data = task.result()
                    if isinstance(data, dict) and (data.get("pages") or [""])[0]:
                        extra: Dict[str, Any] = {}
                        if v8:
                            extra = {"_shape": shapes[index], "_outline": _v8mod.clean_outline(data.get("outline"))}
                            if extra["_outline"] and shapes[index]:
                                extra["_outline"]["plot_shape"] = shapes[index]
                        candidates.append({**data, "_hook": hooks[index], "_seed": seeds[index], **extra})
                else:
                    last_exc = exc
        if not candidates:
            if last_exc:
                raise last_exc
            raise asyncio.TimeoutError()
        # Prefer openings that do not invent family for the child (11 Nov 2026).
        clean = [c for c in candidates if not _quality.invented_family_mentions((c.get("pages") or [""])[0], request)]
        if clean and len(clean) < len(candidates):
            _quality.trace_set(request, "page1_dropped_family", [
                {"hook": c["_hook"], "family": _quality.invented_family_mentions((c.get("pages") or [""])[0], request)}
                for c in candidates if c not in clean
            ])
            candidates = clean
        if v8:
            # A candidate without an outline cannot be judged as a whole story; keep it only if none has one.
            with_outline = [c for c in candidates if c.get("_outline")]
            if with_outline and len(with_outline) < len(candidates):
                _quality.trace_event(request, "page1_dropped_no_outline", count=len(candidates) - len(with_outline))
                candidates = with_outline
        recent_titles = history.get("titles") or []
        for c in candidates:
            c["_title_flags"] = _quality.title_flags(
                c.get("title"), recent_titles, request.childName, request.moral if self._moral_requested(request) else "",
            )
        record: Dict[str, Any] = {
            "candidates": [
                {"hook": c["_hook"], "title": c.get("title"), "opening": (c.get("pages") or [""])[0][:90],
                 "seed": (c.get("_seed") or {}).get("family"),
                 **({"shape": c.get("_shape"), "outline": c.get("_outline")} if v8 else {}),
                 **({"title_flags": c["_title_flags"]} if c["_title_flags"] else {})}
                for c in candidates
            ],
            "generated_ms": int((time.time() - t_start) * 1000),
        }
        chosen = candidates[0]
        notes: Dict[str, Any] = {}
        if len(candidates) > 1:
            t_judge = time.time()
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._gen("judge", request),
                        (_v8mod.build_page1_judge_prompt if v8 else _quality.build_page1_judge_prompt)(
                            request, candidates, self._safe_child_age(request.age),
                            age_standard=self._age_standard(request),
                        ),
                        _quality.PAGE1_JUDGE_SCHEMA, 900, 0,
                    ),
                    timeout=_quality.PAGE1_JUDGE_TIMEOUT_SECONDS,
                )
                verdict = self._clean_json_response(getattr(response, "text", "") or "")
                best = int(verdict.get("best") or 1)
                if 1 <= best <= len(candidates):
                    chosen = candidates[best - 1]
                notes = {k: verdict.get(k) for k in ("story_promise", "childs_want", "stakes_seed", "spare_ideas")}
                fresh = re.sub(r"\s+", " ", str(verdict.get("fresh_title") or "")).strip().strip('"')
                if (
                    chosen.get("_title_flags") and fresh and len(fresh.split()) <= 9
                    and not _quality.title_flags(fresh, recent_titles, request.childName,
                                                 request.moral if self._moral_requested(request) else "")
                ):
                    record["title_replaced"] = {"from": chosen.get("title"), "to": fresh}
                    chosen = {**chosen, "title": fresh}
                record.update({"chosen": best, "reason": str(verdict.get("reason") or "")[:300]})
            except Exception as exc:
                record.update({"chosen": 1, "judge_error": str(exc)[:160]})
            record["judge_ms"] = int((time.time() - t_judge) * 1000)
        else:
            record["chosen"] = 1
        record["notes"] = notes
        record["total_ms"] = int((time.time() - t_start) * 1000)
        _quality.trace_set(request, "page1_best_of", record)
        _quality.trace_set(request, "page1_hook", chosen["_hook"])
        state["opening_notes"] = notes
        state["page1_hook"] = chosen["_hook"]
        if v8 and chosen.get("_outline"):
            state["v8_outline"] = chosen["_outline"]
        chosen_seed = chosen.get("_seed")
        if chosen_seed and base_seed and chosen_seed.get("family") != base_seed.get("family"):
            # Record the opening actually used, so tomorrow's story avoids it.
            state["opening_seed"] = chosen_seed
            seed_trace = _quality.get_trace(request).setdefault("seed", {})
            seed_trace["family"] = chosen_seed.get("family")
            seed_trace["first_choice"] = base_seed.get("family")
        print(f"[QUALITY] page1_best_of candidates={len(candidates)} chosen={record.get('chosen')} hook={chosen['_hook']} ms={record['total_ms']}")
        return {k: v for k, v in chosen.items() if k not in ("_hook", "_title_flags", "_seed", "_shape", "_outline")}

    async def _generate_first_page_response_with_retry(
        self,
        request: GenerateStoryRequest,
        prompt: str,
        response_schema: dict,
        soft_limit_seconds: float,
    ) -> Dict[str, Any]:
        """Generate and parse Page 1 with one fast retry on malformed JSON.

        Keeps the existing Page-1-first contract: the total time spent here is
        bounded by the existing soft limit. If both attempts fail or time runs
        out, the caller uses the local deterministic Page 1 fallback.
        """
        start = time.time()
        last_error: Optional[Exception] = None
        last_response_text: Optional[str] = None

        for attempt in (1, 2):
            elapsed = time.time() - start
            remaining_timeout = max(0.1, soft_limit_seconds - elapsed)
            if remaining_timeout <= 0.25:
                break

            attempt_prompt = prompt
            if (
                attempt > 1
                and not self._is_canon_request(request)
                and not self._is_folk_adventure_request(request)
                and last_error is not None
            ):
                budget = self._standard_bedtime_page_budget(
                    request.age,
                    1,
                    request.storyLanguageCode,
                )
                hard_max = budget.get("hard_max")
                if hard_max is not None:
                    attempt_prompt += f"""

PAGE 1 BUDGET REPAIR:
- The previous Page 1 candidate exceeded or failed the production guard.
- Keep the same quality target: natural cadence, character voice, humour, hook and story promise.
- Compress repetition and decorative elaboration rather than flattening the prose.
- Target {budget['target_min']}-{budget['target_max']} words. HARD MAXIMUM: {hard_max} words.
- Establish only the opening beat and one clear next step; leave Page 2 material for Page 2.
"""
                if str(last_error).startswith("moral_leak_"):
                    attempt_prompt += f"""

MORAL LEAK REPAIR — NON-NEGOTIABLE:
- The previous candidate exposed the private moral label {request.moral!r}.
- Rewrite Page 1 and the title from scratch without using that label.
- Do not replace it with a sentence that explains the same lesson.
- Show only the concrete story setup: what the protagonist wants, what makes it difficult, and the next action.
"""

            t_attempt = time.time()
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._gen("page1", request),
                    attempt_prompt,
                    response_schema,
                    2048,
                ),
                timeout=remaining_timeout,
            )
            print(
                f"[PERF] first_page Gemini attempt={attempt} "
                f"took={time.time() - t_attempt:.2f}s remaining_budget={max(0, soft_limit_seconds - (time.time() - start)):.2f}s"
            )
            self._log_gemini_response_metadata(f"first_page_attempt_{attempt}", response)

            response_text = getattr(response, 'text', None)
            last_response_text = response_text if isinstance(response_text, str) else None
            if not response_text or not isinstance(response_text, str):
                last_error = ValueError('Failed to generate first page: empty response text')
                self._log_gemini_text_preview(f"first_page_attempt_{attempt}", response_text)
                continue

            try:
                story_data = self._clean_json_response(response_text)
                if not isinstance(story_data, dict) or 'title' not in story_data or 'pages' not in story_data:
                    raise ValueError('Invalid first-page story format returned by AI')
            except Exception as parse_exc:
                last_error = parse_exc
                self._log_gemini_text_preview(f"first_page_attempt_{attempt}", response_text)
                print(
                    f"[PERF] first_page parse failed attempt={attempt} "
                    f"error={str(parse_exc)[:300]}"
                )
                # Retry only malformed/invalid JSON. Semantic rejection must not
                # spend the Page-1 latency budget on a second generation call.
                continue

            if self._is_canon_request(request):
                valid, reason = self._validate_canon_first_page(request, story_data)
                if not valid:
                    self._log_gemini_text_preview(f"first_page_attempt_{attempt}", response_text)
                    print(
                        f"[PERF] canon first_page semantic rejected attempt={attempt} "
                        f"error={str(reason)[:300]}"
                    )
                    raise ValueError(reason)
            elif self._is_folk_adventure_request(request):
                valid, reason = self._validate_folk_adventure_first_page(request, story_data)
                if not valid:
                    self._log_gemini_text_preview(f"first_page_attempt_{attempt}", response_text)
                    print(
                        f"[PERF] folk_adventure first_page semantic rejected attempt={attempt} "
                        f"error={str(reason)[:300]}"
                    )
                    raise ValueError(reason)
            else:
                standard_pages = self._sanitize_generated_pages(
                    postprocess_story_pages(story_data.get("pages", []))
                )[:1]
                standard_pages = self._sanitize_standard_bedtime_language_pages(
                    request, standard_pages
                )[:1]
                if not standard_pages:
                    last_error = ValueError("standard_page_1_missing")
                    continue
                # Persist the already-sanitized standard Bedtime Page 1 rather
                # than returning the raw model page and losing language cleanup.
                story_data["pages"] = standard_pages

                base_language = (
                    str(request.storyLanguageCode or "en")
                    .strip()
                    .lower()
                    .replace("_", "-")
                    .split("-", 1)[0]
                )
                if base_language == "es" and re.search(r"»\s+,", standard_pages[0]):
                    last_error = ValueError(
                        "spanish_bedtime_page1_dialogue_attribution_invalid"
                    )
                    print(
                        f"[PERF] spanish_bedtime_dialogue_attribution_rejected "
                        f"page=1 attempt={attempt} "
                        f"reason=space_or_break_before_attribution_comma"
                    )
                    continue

                budget = self._standard_bedtime_page_budget(
                    request.age,
                    1,
                    request.storyLanguageCode,
                )
                hard_max = budget.get("hard_max")
                if hard_max is not None:
                    page_units = self._story_text_units(standard_pages[0], request.storyLanguageCode)
                    if page_units > hard_max:
                        last_error = ValueError(
                            f"standard_page_1_too_long_{page_units}_words_max_{hard_max}"
                        )
                        print(
                            f"[PERF] bedtime_page1_length_rejected attempt={attempt} "
                            f"words={page_units} hard_max={hard_max}"
                        )
                        continue

                moral_leak = self._standard_bedtime_moral_leak_reason(
                    request,
                    title=str(story_data.get("title") or ""),
                    pages=standard_pages,
                )
                if moral_leak:
                    last_error = ValueError(moral_leak)
                    print(
                        f"[PERF] bedtime_moral_leak_rejected page=1 attempt={attempt} "
                        f"reason={moral_leak}"
                    )
                    continue

            return story_data

        if last_response_text:
            raise ValueError(f"First page Gemini JSON failed after retry: {last_error}")
        raise ValueError(f"First page Gemini failed before usable text: {last_error}")

    async def generate_story_first_page(self, request: GenerateStoryRequest, subscription: SubscriptionResponse) -> Dict[str, Any]:
        start_total = time.time()
        print("[PERF] ========================================")
        print(f"[PERF] generate_story_first_page START lang={request.storyLanguageCode} duration={request.durationMin}")

        companion = self._select_companion(request, subscription)

        # Fixed Story Worlds are stored editorial content, not runtime AI
        # generation. Return the complete published translation immediately so
        # the Reader receives the true final page count without an artificial
        # partial state. Standard Bedtime Stories remain on the existing Gemini path.
        fixed_canon = self._fixed_canon_story(request)
        if fixed_canon:
            fixed_pages = fixed_canon['pages']
            expected_pages = len(fixed_pages)
            print(
                "[PERF] fixed_canon_first_page "
                f"slug={fixed_canon['anchor_slug']} "
                f"language={fixed_canon['language_code']} "
                f"version={fixed_canon['version']} "
                f"pages={expected_pages}"
            )
            print(f"[PERF] generate_story_first_page DONE fixed_canon total={time.time() - start_total:.2f}s")
            print("[PERF] ========================================")
            return {
                'title': fixed_canon['title'],
                'pages': fixed_pages,
                'companion': None,
                'expected_pages': expected_pages,
                'generation_status': 'complete',
                'first_page_generation_source': 'fixed_canon_db',
            }

        # Story Worlds Canon is frozen editorial content. If the selected
        # published story/language has no stored approved pages, fail closed.
        # Never reconstruct, condense, summarise, or continue folklore with AI
        # at runtime. Standard Bedtime Stories are unaffected.
        if self._is_canon_request(request):
            raise HTTPException(
                status_code=503,
                detail='This Story World story is not available because its approved frozen master is missing.',
            )

        expected_pages = self._intended_page_count(request)

        if not self.model:
            if self._is_canon_request(request):
                raise HTTPException(
                    status_code=503,
                    detail='Canonical Story Worlds generation is temporarily unavailable',
                )
            page_one = f"Once upon a time, {request.childName} discovered a quiet little path full of wonder. The stars seemed to listen as the bedtime adventure began. With a calm heart, {request.childName} stepped forward to learn something kind about {request.customTheme or self._localized_theme_label(request.theme, request.storyLanguageCode)}."
            pages = postprocess_story_pages([page_one])
            return {
                'title': f"{request.childName}'s Bedtime Adventure",
                'pages': pages[:1],
                'companion': companion,
                'expected_pages': expected_pages,
                'generation_status': 'partial',
                'first_page_generation_source': 'local_standard_fallback',
            }

        try:
            prompt = self._build_first_page_prompt(request, companion)
            print(f"[PERF] first_page prompt chars={len(prompt)}")
            t_gemini = time.time()
            try:
                # Consistency guard: do not let slow or malformed Gemini Page 1
                # output hold the user on the generation screen. Page 1 gets
                # enough JSON output headroom for the JSON structured
                # output path, plus one fast retry if parsing fails. The whole
                # operation remains bounded by FIRST_PAGE_SOFT_LIMIT_SECONDS.
                page1_schema = self._story_response_schema(1, include_title=True)
                if self._v8_applies(request):
                    page1_schema = _v8mod.page1_schema(page1_schema)
                story_data = await self._first_page_best_of(
                    request=request,
                    prompt=prompt,
                    response_schema=page1_schema,
                    soft_limit_seconds=FIRST_PAGE_SOFT_LIMIT_SECONDS,
                )
                if self._v8_applies(request):
                    self._store_v8_outline(request, story_data)
            except asyncio.TimeoutError:
                elapsed = time.time() - t_gemini
                if self._is_canon_request(request):
                    print(
                        f"[PERF] canon first_page timed out after {elapsed:.2f}s; "
                        "failing closed to prevent unsafe Canon fallback content"
                    )
                    raise HTTPException(
                        status_code=503,
                        detail='Canonical story generation timed out. Please try again.',
                    )
                story_data = None
                if self._v8_applies(request):
                    # Bedtime (1 Dec 2026): try the backup model once before the emergency page.
                    _quality.mark_slow_evening(request, "page1")
                    backup_token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model())
                    try:
                        _quality.trace_event(request, "page1_slow_backup", model=_quality.slow_backup_model())
                        print(f"[PERF] first_page slow after {elapsed:.2f}s; trying backup model {_quality.slow_backup_model()}")
                        story_data = await self._generate_first_page_response_with_retry(
                            request=request, prompt=prompt, response_schema=page1_schema,
                            soft_limit_seconds=_quality.BEDTIME_PAGE1_BACKUP_TIMEOUT_SECONDS,
                        )
                        if not (isinstance(story_data, dict) and (story_data.get("pages") or [""])[0]):
                            story_data = None
                    except Exception as backup_exc:
                        print(f"[PERF] first_page backup failed: {str(backup_exc)[:200]}")
                        story_data = None
                    finally:
                        _quality.SLOW_BACKUP_MODEL_CTX.reset(backup_token)
                    if story_data is not None:
                        self._store_v8_outline(request, story_data)
                        _quality.trace_set(request, "page1_source_backup", _quality.slow_backup_model())
            if story_data is None:
                elapsed = time.time() - t_gemini
                print(
                    f"[PERF] first_page Gemini soft limit hit after {elapsed:.2f}s; "
                    "using fast fallback page 1"
                )
                fallback = self._build_first_page_fallback(request, companion)
                fallback['generation_fallback_reason'] = 'first_page_timeout'
                fallback['first_page_generation_source'] = 'fallback_timeout'
                fallback_page = (fallback.get('pages') or [''])[0]
                print(f"[PERF] first_page_size fallback words={len(fallback_page.split())} chars={len(fallback_page)}")
                print(f"[PERF] generate_story_first_page DONE fallback total={time.time() - start_total:.2f}s")
                print("[PERF] ========================================")
                return fallback

            elapsed = time.time() - t_gemini
            print(f"[PERF] first_page Gemini completed total={elapsed:.2f}s")

            pages = self._sanitize_generated_pages(postprocess_story_pages(story_data.get('pages', [])))[:1]
            if not pages:
                raise ValueError('First-page story returned no pages')

            if self._is_canon_request(request):
                canon_title = str(self._canon_contract(request).get('title') or story_data.get('title') or '').strip()
                if canon_title:
                    story_data['title'] = canon_title

            page_one_words = len(pages[0].split())
            page_one_chars = len(pages[0])
            print(f"[PERF] first_page_size words={page_one_words} chars={page_one_chars}")
            print(f"[PERF] first_page_ready_for_response pages=1 expected_pages={expected_pages}")
            print(f"[PERF] generate_story_first_page DONE total={time.time() - start_total:.2f}s")
            print("[PERF] ========================================")
            return {
                'title': story_data['title'],
                'pages': pages,
                'companion': companion,
                'expected_pages': expected_pages,
                'generation_status': 'partial',
                'first_page_generation_source': 'gemini_primary',
            }
        except HTTPException:
            raise
        except Exception as exc:
            # Never fall back to full story generation inside the initial
            # Page-1 request. For non-English Canon, fail closed rather than
            # exposing untranslated source material.
            if self._is_canon_request(request):
                print(f"[PERF] canon first_page failed closed: {exc}")
                raise HTTPException(
                    status_code=503,
                    detail='Canonical story generation is temporarily unavailable. Please try again.',
                )
            print(f"[PERF] first_page failed, using deterministic page 1 fallback: {exc}")
            fallback = self._build_first_page_fallback(request, companion)
            fallback['generation_fallback_reason'] = 'first_page_exception'
            fallback['first_page_generation_source'] = 'fallback_exception'
            return fallback

    def _quality_layer_applies(self, request: GenerateStoryRequest, min_age: int) -> bool:
        return (
            bool(self.model)
            and not self._is_canon_request(request)
            and not self._is_folk_adventure_request(request)
            and self._safe_child_age(request.age) >= min_age
        )

    async def _ensure_story_plan(
        self,
        request: GenerateStoryRequest,
        title: str,
        current_pages: list[str],
        companion: Optional[dict] = None,
        background_check: bool = False,
    ) -> None:
        """Fix 1: plan Pages 2-7 once, in the background, before Page 2.

        background_check (draft-and-revise): Page 2 is written from the plan
        straight away while the plan check runs alongside it; the check may
        revise Pages 3-7 but keeps the Page 2 beat exactly as written.

        Runs while Page 1 is being read aloud, so it adds no parent-visible
        wait. Fails open: without a plan the story continues exactly as before.
        """
        state = _quality.get_state(request)
        if state.get("plan") or not current_pages or len(current_pages) > 1:
            return
        if not _quality.bedtime_switch_on("BEDTIME_STORY_PLAN_ENABLED"):
            _quality.trace_set(request, "plan_status", "disabled")
            return
        if not self._quality_layer_applies(request, _quality.PLAN_MIN_AGE):
            _quality.trace_set(request, "plan_status", "not_applicable")
            return
        t_start = time.time()
        try:
            history = self._recent_story_history(request)
            banned = _quality.avoid_names_for(request, history, companion)
            v8_outline = state.get("v8_outline") if self._v8_applies(request) else None
            if v8_outline and v8_outline.get("plot_shape") in _quality._PLOT_SHAPE_TEXT:
                state["plot_shape_options"] = [v8_outline["plot_shape"]]
                _quality.trace_set(request, "plot_shape_options", state["plot_shape_options"])
            elif self._v8_applies(request):
                state["plot_shape_options"] = _v8mod.choose_shapes(
                    self._safe_child_age(request.age), history.get("plot_shapes") or [],
                )
                _quality.trace_set(request, "plot_shape_options", state["plot_shape_options"])
            elif _quality.prompts_v5_enabled():
                state["plot_shape_options"] = _quality.choose_plot_shapes(
                    self._safe_child_age(request.age), history.get("plot_shapes") or [],
                )
                _quality.trace_set(request, "plot_shape_options", state["plot_shape_options"])
            prompt = _quality.build_plan_prompt(
                request=request,
                title=title,
                page_one=current_pages[0],
                moral_requested=self._moral_requested(request),
                avoid_block=(
                    (_v8mod.opening_notes_block(state.get("opening_notes")) if self._v8_applies(request)
                     else _quality.opening_notes_block(state.get("opening_notes"), state.get("page1_hook")))
                    + _quality.avoid_repeats_block(request, history, companion)
                ),
                age=self._safe_child_age(request.age),
            )
            plan = None
            banned_used: list[str] = []
            bedtime_v8 = self._v8_applies(request)
            for plan_attempt in range(1, 3):
                attempt_prompt = prompt
                if banned_used:
                    attempt_prompt += (
                        "\nREJECTED: your previous plan used these banned names: "
                        + ", ".join(banned_used)
                        + ". Write the whole plan again with fresh, easy-to-say names instead.\n"
                    )
                # Bedtime slow evening: plan straight on the backup model, with a short thinking budget.
                plan_backup = bedtime_v8 and _quality.slow_evening(request)
                if plan_attempt == 1:
                    thinking = _quality.PLAN_BACKUP_THINKING_BUDGET if plan_backup else _quality.plan_thinking_budget()
                else:
                    thinking = 0
                try:
                    try:
                        if bedtime_v8 and plan_attempt == 1 and not plan_backup and _v8mod.v8f_enabled():
                            response, thinking, plan_backup = await self._plan_race(request, attempt_prompt)
                        else:
                            response = await self._plan_call(request, attempt_prompt, thinking, plan_backup)
                    except asyncio.TimeoutError:
                        raise
                    except Exception as backup_exc:
                        if not (plan_backup and thinking):
                            raise
                        # The backup model refused thinking: plan on it without thinking instead.
                        _quality.trace_event(request, "plan_backup_thinking_error", error=str(backup_exc)[:120])
                        thinking = 0
                        response = await self._plan_call(request, attempt_prompt, 0, plan_backup)
                except asyncio.TimeoutError:
                    if thinking:
                        # Thinking plan too slow: fall back to a fast plan so Page 2 is never late.
                        _quality.trace_event(request, "plan_thinking_timeout", attempt=plan_attempt, backup=bool(plan_backup))
                    elif plan_backup or not bedtime_v8:
                        raise
                    if bedtime_v8:
                        _quality.mark_slow_evening(request, "plan")
                        plan_backup = True
                        _quality.trace_event(request, "plan_slow_backup", attempt=plan_attempt,
                                             model=_quality.slow_backup_model())
                    thinking = 0
                    response = await self._plan_call(request, attempt_prompt, 0, plan_backup)
                _quality.trace_set(request, "plan_thinking_budget", thinking)
                candidate = self._clean_json_response(getattr(response, "text", "") or "")
                if not _quality.plan_is_valid(candidate):
                    raise ValueError("plan missing required fields")
                # Names already on Page 1 are part of the fixed story, not new choices.
                banned_used = [
                    name for name in _quality.banned_names_in_text(_quality.plan_text(candidate), banned)
                    if not _quality.banned_names_in_text(current_pages[0], [name])
                ]
                plan = candidate
                _quality.trace_set(request, "plan_attempts", plan_attempt)
                if banned_used:
                    _quality.trace_event(request, "plan_banned_names", attempt=plan_attempt, names=", ".join(banned_used))
                if banned_used and _quality.prompts_v5_enabled():
                    # Swap the names instead of writing the whole plan again (saves a full plan call).
                    renamed, mapping = _quality.rename_names_in_plan(
                        plan, banned_used, extra_avoid=history.get("names") or [], keep_text=current_pages[0],
                    )
                    if mapping and _quality.plan_is_valid(renamed):
                        plan = renamed
                        state.setdefault("continuation_name_map", {}).update(mapping)
                        _quality.trace_set(request, "plan_renamed", mapping)
                        banned_used = []
                if not banned_used:
                    break
            if banned_used:
                _quality.trace_set(request, "plan_banned_names_kept", banned_used)
            plan["beats"] = _quality.clean_beats(plan["beats"][:6])
            if v8_outline and v8_outline.get("plot_shape") in _quality._PLOT_SHAPE_TEXT:
                plan["plot_shape"] = v8_outline["plot_shape"]  # the outline already chose the shape
            if background_check and _quality.plan_check_enabled():
                state["plan"] = plan
                _quality.trace_set(request, "plan_status", "ok")
                _quality.trace_set(request, "plan", plan)
                state["plan_check_task"] = asyncio.create_task(
                    self._background_plan_check(request, prompt, plan, current_pages[0], banned)
                )
                return
            plan = await self._check_and_revise_plan(request, prompt, plan, current_pages[0], banned)
            state["plan"] = plan
            _quality.trace_set(request, "plan_status", "ok")
            _quality.trace_set(request, "plan", plan)
        except Exception as exc:
            _quality.trace_set(request, "plan_status", f"failed:{str(exc)[:160]}")
            print(f"[QUALITY] story_plan_failed error={str(exc)[:200]}")
        finally:
            _quality.trace_set(request, "plan_ms", int((time.time() - t_start) * 1000))

    async def _plan_race(self, request: GenerateStoryRequest, prompt: str):
        """Bedtime: the main model plans with thinking; if it is still going after PLAN_RACE_AFTER_SECONDS (or fails),
        the backup starts too, with thinking. The first good plan wins. Returns (response, thinking, used_backup)."""
        main_thinking = _quality.plan_thinking_budget()
        backup_thinking = _quality.PLAN_BACKUP_THINKING_BUDGET
        main = asyncio.ensure_future(self._plan_call(request, prompt, main_thinking, False))
        done, _ = await asyncio.wait({main}, timeout=_quality.PLAN_RACE_AFTER_SECONDS)
        if main in done and main.exception() is None:
            return main.result(), main_thinking, False
        _quality.trace_event(request, "plan_race_backup_started", main_failed=main in done)
        backup = asyncio.ensure_future(self._plan_call(request, prompt, backup_thinking, True))
        pending = {t for t in (main, backup) if not t.done()}
        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    if task.exception() is None:
                        if task is backup:
                            _quality.mark_slow_evening(request, "plan")
                            _quality.trace_event(request, "plan_slow_backup", attempt=1, model=_quality.slow_backup_model(), race=True)
                            return task.result(), backup_thinking, True
                        _quality.trace_event(request, "plan_race_main_won")
                        return task.result(), main_thinking, False
            if backup.done() and isinstance(backup.exception(), Exception) and not isinstance(backup.exception(), asyncio.TimeoutError):
                # The backup refused thinking: one fast plan on it without thinking.
                _quality.trace_event(request, "plan_backup_thinking_error", error=str(backup.exception())[:120])
                return await self._plan_call(request, prompt, 0, True), 0, True
            raise asyncio.TimeoutError()
        finally:
            for task in (main, backup):
                if not task.done():
                    task.cancel()
                elif not task.cancelled():
                    task.exception()  # mark as retrieved

    async def _plan_call(self, request: GenerateStoryRequest, prompt: str, thinking: int, backup: bool):
        """One plan call. backup=True (Bedtime slow evening): the backup model (short thinking on the first try)."""
        token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model()) if backup else None
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(
                    self._gen("planner", request), prompt, _quality.plan_response_schema(),
                    _quality.PLAN_MAX_OUTPUT_TOKENS if thinking else 1600, thinking,
                ),
                timeout=(
                    (_quality.PLAN_BACKUP_THINKING_TIMEOUT_SECONDS if backup else _quality.PLAN_TIMEOUT_SECONDS) if thinking
                    else (_quality.PLAN_BACKUP_TIMEOUT_SECONDS if backup else _quality.PLAN_FAST_TIMEOUT_SECONDS)
                ),
            )
        finally:
            if token is not None:
                _quality.SLOW_BACKUP_MODEL_CTX.reset(token)

    async def _background_plan_check(
        self, request: GenerateStoryRequest, plan_prompt: str, plan: dict, page_one: str, banned: list[str],
    ) -> None:
        """Plan check run alongside Page 2 (draft-and-revise). The Page 2 beat is locked."""
        try:
            checked = await self._check_and_revise_plan(request, plan_prompt, plan, page_one, banned, lock_first_beat=True)
            state = _quality.get_state(request)
            state["plan"] = checked
            _quality.trace_set(request, "plan", checked)
        except Exception as exc:
            print(f"[QUALITY] background_plan_check_failed error={str(exc)[:200]}")

    async def _await_background_plan_check(self, request: GenerateStoryRequest) -> None:
        task = _quality.get_state(request).pop("plan_check_task", None)
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=2 * _quality.PLAN_CHECK_TIMEOUT_SECONDS + 5)
        except Exception as exc:
            _quality.trace_event(request, "plan_check_wait_failed", error=str(exc)[:160])

    async def _check_and_revise_plan(
        self,
        request: GenerateStoryRequest,
        plan_prompt: str,
        plan: dict,
        page_one: str,
        banned: list[str],
        lock_first_beat: bool = False,
    ) -> dict:
        """v5: a strict, fast editor check of the plan; one revision if it fails.

        Fails open: any error keeps the original plan. Switch off with
        BEDTIME_PLAN_CHECK_ENABLED=0.
        """
        if not _quality.plan_check_enabled():
            _quality.trace_set(request, "plan_check", {"status": "disabled"})
            return plan
        if self._v8_applies(request) and _quality.slow_evening(request) and not _quality.SLOW_BACKUP_MODEL_CTX.get():
            # Bedtime slow evening: the plan check runs on the backup model too.
            token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model())
            try:
                _quality.trace_event(request, "plan_check_slow_backup", model=_quality.slow_backup_model())
                return await self._check_and_revise_plan(
                    request, plan_prompt, plan, page_one, banned, lock_first_beat=lock_first_beat,
                )
            finally:
                _quality.SLOW_BACKUP_MODEL_CTX.reset(token)
        t_start = time.time()
        record: Dict[str, Any] = {"status": "error"}
        try:
            age = self._safe_child_age(request.age)
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._gen("planner", request),
                    _quality.build_plan_check_prompt(request, page_one, plan, age),
                    _quality.plan_check_schema(), 800, 0,
                ),
                timeout=_quality.PLAN_CHECK_TIMEOUT_SECONDS,
            )
            check = _quality.evaluate_plan_check(self._clean_json_response(getattr(response, "text", "") or ""))
            structural = _quality.structural_plan_issues(plan, request, page_one)
            if structural:
                check["passed"] = False
                check["structural"] = [k for k, _ in structural]
                for key, _ in structural:
                    if key not in ("signature_delight",) and key not in check["failed_critical"]:
                        check["failed_critical"].append(key)
                check["issues"] = [*[issue for _, issue in structural], *check["issues"]][:8]
            record = {"status": "passed" if check["passed"] else "failed", **check}
            if not check["passed"]:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._gen("planner", request),
                        _quality.build_plan_revision_prompt(
                            plan_prompt, plan, check,
                            locked_first_beat=(plan.get("beats") or [""])[0] if lock_first_beat else None,
                        ),
                        _quality.plan_response_schema(), 1600, 0,
                    ),
                    timeout=_quality.PLAN_CHECK_TIMEOUT_SECONDS,
                )
                revised = self._clean_json_response(getattr(response, "text", "") or "")
                new_banned = [
                    name for name in _quality.banned_names_in_text(_quality.plan_text(revised), banned)
                    if not _quality.banned_names_in_text(page_one, [name])
                ]
                if new_banned and _quality.plan_is_valid(revised):
                    renamed, mapping = _quality.rename_names_in_plan(revised, new_banned, keep_text=page_one)
                    if mapping:
                        revised = renamed
                        _quality.get_state(request).setdefault("continuation_name_map", {}).update(mapping)
                        new_banned = []
                if _quality.plan_is_valid(revised) and not new_banned:
                    revised["beats"] = _quality.clean_beats(revised["beats"][:6])
                    if lock_first_beat and plan.get("beats") and revised["beats"]:
                        revised["beats"][0] = plan["beats"][0]  # Page 2 is already being written from it
                    record["status"] = "revised"
                    _quality.trace_set(request, "plan_original", plan)
                    plan = revised
                else:
                    record["status"] = "revision_rejected"
                    record["revision_problem"] = "banned names" if new_banned else "invalid plan"
        except Exception as exc:
            record = {"status": f"error:{(str(exc) or type(exc).__name__)[:160]}"}
            print(f"[QUALITY] plan_check_failed error={str(exc)[:200]}")
        finally:
            record["ms"] = int((time.time() - t_start) * 1000)
            _quality.trace_set(request, "plan_check", record)
            print(f"[QUALITY] plan_check status={record.get('status')} failed={record.get('failed_critical')}")
        return plan

    def _draft_revise_applies(self, request: GenerateStoryRequest) -> bool:
        return _quality.draft_revise_enabled() and self._best_of_applies(request)

    def _build_rewrite_prompt(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        pages: list[str],
        targets: list[Dict[str, Any]],
        final_page_number: Optional[int] = None,
    ) -> str:
        blocks = self._language_and_character_blocks(request, companion)
        language_code = (request.storyLanguageCode or "en").lower()[:2]
        state = _quality.get_state(request)
        plan = state.get("plan") or {}
        beats = plan.get("beats") or []
        total = len(pages)
        story = "\n\n".join(
            f"Page {i + 1}{' (FIXED)' if (i + 1) not in {t['page'] for t in targets} else ' (REWRITE)'}: {p}"
            for i, p in enumerate(pages)
        )
        jobs = []
        for t in targets:
            n = t["page"]
            budget = self._standard_bedtime_page_budget(request.age, n, request.storyLanguageCode)
            beat = beats[n - 2] if 0 <= n - 2 < len(beats) else ""
            jobs.append(
                f"PAGE {n}:\n- Problem: {t['problem']}\n- Fix: {t['fix']}\n"
                + (f"- Planned beat: {beat}\n" if beat else "")
                + f"- Length: {budget['target_min']}-{budget['target_max']} {budget['unit_label']}"
                + (f" (hard maximum {budget['hard_max']})" if budget.get('hard_max') else "")
                + "\n" + _quality.v5_page_role(self._very_young_bedtime_page_role(request.age, n))
            )
        final_page_number = final_page_number or total
        if self._v8_applies(request):
            v8_jobs = []
            shape = self._v8_plot_shape(request)
            for t in targets:
                n = t["page"]
                budget = self._standard_bedtime_page_budget(request.age, n, request.storyLanguageCode)
                beat = beats[n - 2] if 0 <= n - 2 < len(beats) else ""
                v8_jobs.append(
                    f"PAGE {n}:\n- Problem: {t['problem']}\n- Fix: {t['fix']}\n"
                    + (f"- Planned beat: {beat}\n" if beat else "")
                    + f"- Length: {budget['target_min']}-{budget['target_max']} {budget['unit_label']}"
                    + (f" (hard maximum {budget['hard_max']})" if budget.get('hard_max') else "")
                    + "\n" + _v8mod.page_map_block(shape, self._safe_child_age(request.age), [n])
                )
            final_in = any(t["page"] == final_page_number for t in targets)
            return f"""Revise specific pages of this PillowTales story. Write ONLY in {blocks['language_name']}.
{self._bedtime_native_editorial_block(language_code)}
The pages marked FIXED will be read exactly as they are, so each rewritten page must flow naturally from the page before it
and into the page after it, keep every name, object and fact consistent, and fix ONLY the stated problem while keeping what works.

STORY FACTS:
- Title: {title}
- Child: {request.childName}
- Theme: {blocks['effective_theme']}
{("- Moral (private): " + str(request.moral) + chr(10)) if self._moral_requested(request) else ""}
{self._story_spine_block(request=request, title=title, first_page=pages[0])}
{self._v8_rules_text(request)}
{_quality.avoid_repeats_block(request, state.get("history") or {}, companion)}
{_v8mod.ending_block(final_page_number) if final_in else ""}

CURRENT DRAFT:
{story}

PAGES TO REWRITE:
{chr(10).join(v8_jobs)}

OUTPUT: return only JSON {{"pages":[{{"page":<number>,"text":"..."}}]}} with exactly one entry per page listed above.
Plain prose only. {"The final page must end with exactly: The End." if final_in else ""}
"""
        ending = self._ending_engine_rules() if any(t["page"] == final_page_number for t in targets) else ""
        return f"""Revise specific pages of this bedtime story. Write ONLY in {blocks['language_name']}.
{self._bedtime_native_editorial_block(language_code)}
The pages marked FIXED will be read exactly as they are, so each rewritten page must flow naturally from the page before it
and into the page after it, keep every name, object and fact consistent, and fix ONLY the stated problem while keeping what works.

STORY FACTS:
- Title: {title}
- Child: {request.childName}
- Theme: {blocks['effective_theme']}
- Moral: {request.moral}

{self._story_spine_block(request=request, title=title, first_page=pages[0])}
{_quality.v5_craft_block(self._moral_requested(request), request.moral)}{_quality.extra_page_rules(request)}
{self._oxford_inspired_age_profile_block(request.age)}
{self._age_vocabulary_block(request.age)}
{_quality.avoid_repeats_block(request, state.get("history") or {}, companion)}
{ending}

CURRENT DRAFT:
{story}

PAGES TO REWRITE:
{chr(10).join(jobs)}

OUTPUT: return only JSON {{"pages":[{{"page":<number>,"text":"..."}}]}} with exactly one entry per page listed above.
Plain prose only. {"The final page must end with exactly: The End." if ending else ""}
"""

    async def _draft_and_revise_pages(
        self,
        request: GenerateStoryRequest,
        companion: Optional[dict],
        title: str,
        working_pages: list[str],
        story_id: str,
        user_id: str,
        expected_pages: int,
    ) -> list[str]:
        """Draft-and-revise (2026-11-10): write Pages 2-N in one call, publish
        Page 2, let an editor read the whole draft, rewrite up to 3 flagged
        pages (3-N), keep the existing Page 7 review, and return Pages 2-N.

        Returns [] on any failure (the normal page-by-page loop then runs), or
        Pages 2-6 if Page 7 does not pass its checks (the loop then writes
        Page 7 the established way). Every page still passes the existing
        validators. Switch off with BEDTIME_DRAFT_REVISE=0.
        """
        record: Dict[str, Any] = {"status": "started"}
        t_start = time.time()
        state = _quality.get_state(request)
        state.pop("draft_moral_leaks", None)
        first_new = len(working_pages) + 1
        try:
            draft = await self._generate_remaining_pages_batch(
                request=request,
                companion=companion,
                title=title,
                working_pages=working_pages,
                batch_count=expected_pages - len(working_pages),
                timeout_seconds=_quality.draft_timeout_seconds(),
                max_attempts_override=1,
                lenient_draft=True,
                gen_role="draft",
            )
        except Exception as exc:
            record.update({"status": "draft_failed", "error": str(exc)[:200]})
            _quality.trace_set(request, "draft_revise", record)
            print(f"[QUALITY] draft_failed falling_back_to_page_by_page error={str(exc)[:200]}")
            return []
        pages = postprocess_story_pages([*working_pages, *draft])
        pages = self._sanitize_standard_bedtime_language_pages(request, pages)[:expected_pages]
        if len(pages) <= len(working_pages):
            record.update({"status": "draft_empty"})
            _quality.trace_set(request, "draft_revise", record)
            return []
        complete = len(pages) >= expected_pages
        if complete:
            pages[-1] = self._ensure_the_end(pages[-1])
        leaks = [n for n in (state.pop("draft_moral_leaks", None) or []) if first_new <= n <= len(pages)]
        record.update({"draft_pages": len(pages) - len(working_pages), "complete_draft": complete, "moral_word_pages": leaks})
        record["draft_ms"] = int((time.time() - t_start) * 1000)

        # When drafting from Page 2, Page 2 goes live now (unless it needs a fix).
        if first_new == 2 and first_new not in leaks:
            self._publish_partial_story_pages(
                story_id=story_id, user_id=user_id, working_pages=pages[:first_new],
                expected_pages=expected_pages, generation_error=None,
            )

        # Slow evening: the Page 3 fix, the editor and its page fixes run on the backup model too.
        edit_backup = self._v8_applies(request) and _quality.slow_evening(request)
        edit_token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model()) if edit_backup else None
        if edit_backup:
            record["editor_model"] = _quality.slow_backup_model()
        try:
            # Bedtime (2 Dec 2026): Page 3 goes live as soon as the draft arrives, so a parent reading a short
            # Page 1-2 (young children) or on a slow evening isn't kept waiting by the editor. It still passes the
            # instant checks (moral word, invented family, hard to read aloud) first: if one fails, Page 3 gets a
            # quick fix of its own, then goes live. Once live, Page 3 is never changed.
            early_page, early_fixed = 0, []
            if (self._v8_applies(request) and first_new in (2, 3) and len(pages) >= 3 and expected_pages > 3
                    and not (first_new == 2 and 2 in leaks)):
                target = self._instant_page_target(request, pages, 3, leaks)
                if target:
                    record["page3_quick_fix"] = target["problem"][:160]
                    t_fix = time.time()
                    early_fixed = await self._apply_page_rewrites(
                        request, companion, title, pages, [target], expected_pages, complete, record,
                        timeout=_quality.PAGE3_FIX_TIMEOUT_SECONDS, error_key="page3_fix_error",
                    )
                    record["page3_fix_ms"] = int((time.time() - t_fix) * 1000)
                    leaks = [n for n in leaks if n not in early_fixed]
                if 3 not in leaks and not self._instant_page_target(request, pages, 3, leaks):
                    early_page = 3
                    self._publish_partial_story_pages(
                        story_id=story_id, user_id=user_id, working_pages=pages[:3],
                        expected_pages=expected_pages, generation_error=None,
                    )
                    record["page3_early"] = True
                    _quality.trace_event(request, "page3_early", ms=int((time.time() - t_start) * 1000),
                                         fixed=bool(early_fixed))
            return await self._draft_editor_and_rewrite(
                request, companion, title, working_pages, story_id, user_id, expected_pages,
                record, t_start, state, first_new, pages, complete, leaks, early_page, early_fixed,
            )
        finally:
            if edit_token is not None:
                _quality.SLOW_BACKUP_MODEL_CTX.reset(edit_token)

    def _instant_page_target(self, request: GenerateStoryRequest, pages: list[str], n: int, leaks: list[int]) -> Optional[Dict[str, Any]]:
        """The no-AI checks the draft path runs on a page (moral word, invented family, hard to read aloud),
        as a rewrite target, or None if the page passes."""
        if n in leaks:
            return {"page": n, "problem": f"The page says the moral word {request.moral!r} out loud.",
                    "fix": f"Remove the word {request.moral!r} and any explanation of the lesson; keep the same events and show the idea only through what the characters do."}
        fam = _quality.invented_family_mentions(pages[n - 1], request, already_told=pages[0])
        if fam:
            return {"page": n, "problem": "The page gives the child family the parent did not add: " + ", ".join(fam[:3]) + ".",
                    "fix": "Replace them with a story character already in the story (or the child's own memory or habit); keep the same events."}
        if self._v8_applies(request) and _v8mod.v8d_enabled():
            issue = _v8mod.read_aloud_issue(pages[n - 1], self._safe_child_age(request.age))
            if issue:
                return {"page": n, "problem": "Hard to read aloud: " + issue + ".",
                        "fix": "Keep the same events but make it easy to read aloud: fewer, shorter sentences, one clear picture, nothing new added."}
        return None

    async def _apply_page_rewrites(
        self, request, companion, title, pages: list[str], targets: list[Dict[str, Any]], expected_pages: int,
        complete: bool, record: Dict[str, Any], timeout: float, error_key: str = "rewrite_error",
    ) -> list[int]:
        """One rewrite call for the flagged pages; each page is re-validated and replaced in place. Returns the pages accepted."""
        accepted: list[int] = []
        try:
            response = await asyncio.wait_for(
                asyncio.to_thread(
                    self._gen("pages", request),  # small fixes: Flash (Pro took 17-30 s for these)
                    self._build_rewrite_prompt(request, companion, title, pages, targets, final_page_number=expected_pages),
                    _quality.REWRITE_SCHEMA,
                ),
                timeout=timeout,
            )
            result = self._clean_json_response(getattr(response, "text", "") or "")
            wanted = {t["page"] for t in targets}
            for item in result.get("pages") or []:
                try:
                    n = int(item.get("page"))
                except Exception:
                    continue
                if n not in wanted or n > len(pages):
                    continue
                candidate = self._valid_generated_pages([str(item.get("text") or "")], 1, request=request, start_page_number=n)
                if not candidate:
                    continue
                text = self._sanitize_generated_pages(candidate)[0]
                if self._standard_bedtime_moral_leak_reason(request, title=title, pages=[text]):
                    continue
                if _quality.invented_family_mentions(text, request, already_told=pages[0]):
                    continue  # a rewrite must never add (or keep) invented family
                if complete and n == expected_pages:
                    text = self._ensure_the_end(text)
                    ok, _ = self._validate_final_page(text, pages[:-1], request.storyLanguageCode, request=request)
                    if not ok:
                        continue
                text = self._freshen_continuation_names(request, [text], pages[:1], companion)[0]
                pages[n - 1] = text
                accepted.append(n)
        except Exception as exc:
            record[error_key] = str(exc)[:160]
        return accepted

    async def _draft_editor_and_rewrite(
        self, request, companion, title, working_pages, story_id, user_id, expected_pages,
        record, t_start, state, first_new, pages, complete, leaks, early_page, early_fixed,
    ) -> list[str]:
        # Editor: read the whole draft (only pages after Page 2 may be changed for craft).
        targets: list[Dict[str, Any]] = []
        t_edit = time.time()
        if len(pages) > first_new:
            try:
                response = await asyncio.wait_for(
                    asyncio.to_thread(
                        self._gen("planner", request),
                        _quality.build_editor_prompt(
                            request, title, pages, state.get("plan"),
                            self._safe_child_age(request.age), self._moral_requested(request),
                            age_standard=self._age_standard(request),
                            final_page_number=expected_pages,
                        ),
                        _quality.EDITOR_SCHEMA, 2500, _quality.EDITOR_THINKING_BUDGET,
                    ),
                    timeout=_quality.EDITOR_TIMEOUT_SECONDS,
                )
                review = self._clean_json_response(getattr(response, "text", "") or "")
                targets = _quality.editor_rewrite_targets(review, len(pages))
                record["editor_notes"] = [str(n)[:200] for n in (review.get("overall_notes") or [])][:4]
            except Exception as exc:
                record["editor_error"] = str(exc)[:160]
            record["editor_ms"] = int((time.time() - t_edit) * 1000)

        # Deterministic checks always feed the rewrite list: moral word said aloud, weak final page.
        forced: list[Dict[str, Any]] = [
            {"page": n, "problem": f"The page says the moral word {request.moral!r} out loud.",
             "fix": f"Remove the word {request.moral!r} and any explanation of the lesson; keep the same events and show the idea only through what the characters do."}
            for n in leaks
        ]
        for n in range(first_new, len(pages) + 1):
            fam = _quality.invented_family_mentions(pages[n - 1], request, already_told=pages[0])
            if fam and n not in {t["page"] for t in forced}:
                forced.append({"page": n, "problem": "The page gives the child family the parent did not add: " + ", ".join(fam[:3]) + ".",
                               "fix": "Replace them with a story character already in the story (or the child's own memory or habit); keep the same events."})
                record.setdefault("invented_family_pages", []).append(n)
        if complete:
            final_ok, final_reason = self._validate_final_page(pages[-1], pages[:-1], request.storyLanguageCode, request=request)
            if not final_ok and expected_pages not in leaks:
                forced.append({"page": expected_pages, "problem": final_reason, "fix": "Rewrite the final page as a complete, settled ending with no new events."})
        if self._v8_applies(request) and _v8mod.v8d_enabled():
            # v8d: a measured read-aloud check (no AI). Overlong pages and breath-busting sentences are always rewritten.
            for n in range(max(first_new, 3), len(pages) + 1):
                issue = _v8mod.read_aloud_issue(pages[n - 1], self._safe_child_age(request.age))
                if issue and n not in {t["page"] for t in forced} and len(record.get("read_aloud_pages", [])) < 3:
                    forced.append({"page": n, "problem": "Hard to read aloud: " + issue + ".",
                                   "fix": "Keep the same events but make it easy to read aloud: fewer, shorter sentences, one clear picture, nothing new added."})
                    record.setdefault("read_aloud_pages", []).append(n)
        if complete and self._v8_applies(request) and _v8mod.v8f_enabled():
            # v8f: a last page under the age's length can't carry the payoff; send it back with the payoff brief.
            final_min = self._standard_bedtime_page_budget(request.age, 7, request.storyLanguageCode).get("target_min")
            if _v8mod.v8g_enabled():
                final_min = _v8mod._G().final_page_min(final_min)  # v8g: "about as long as the other pages"
            short = None if str(request.storyLanguageCode or "en").lower().startswith("ja") else _v8mod.final_page_short(pages[-1], final_min)
            if short:
                payoff = ("Make it the big-moment page: show the child's idea working and the Page 1 want coming true, with the child at "
                          "the centre, then one last delight (a surprise, a laugh or a reward) that only happens because of what the child did, "
                          f"never an action replayed from earlier, made from things already in the story, so the page has at least {final_min} words. "
                          "Don't let the child only sit, rest, watch or share a snack instead of the big moment; one or two calm lines "
                          "after it that echo Page 1 are good. End with: The End.")
                existing = next((t for t in forced if t["page"] == expected_pages), None)
                if existing:
                    # One clear brief, not two that pull against each other ("nothing new" vs "one last delight").
                    existing["problem"] += " Also " + short + "."
                    existing["fix"] = (payoff + " Keep it complete and settled (no new character, place or problem) and easy "
                                       "to read aloud: short, clear sentences and one clear picture at a time.")
                else:
                    forced.append({"page": expected_pages, "problem": "Weak ending: " + short + ".", "fix": payoff})
                record["short_final_page"] = short
        if complete and self._v8_applies(request) and _v8mod.v8g_enabled() and str(request.storyLanguageCode or "en").lower()[:2] in ("en", "es"):
            # v8g b: the child must have the last moment, not sit and watch (measured on the last two sentences; d: + Spanish).
            passive = _v8mod._G().passive_ending(pages[-1], request.childName, getattr(request, "gender", None),
                                                 str(request.storyLanguageCode or "en"))
            if passive:
                existing = next((t for t in forced if t["page"] == expected_pages), None)
                if existing:
                    existing["problem"] += " Also " + passive + "."
                    existing["fix"] += " " + _v8mod._G().PASSIVE_ENDING_FIX
                else:
                    forced.append({"page": expected_pages, "problem": "Weak ending: " + passive + ".", "fix": _v8mod._G().PASSIVE_ENDING_FIX})
                record["passive_ending"] = passive
        if self._v8_applies(request) and _v8mod.v8g_enabled():
            # v8g d: grown-up words for ages 3-6 (English). Added to a page already being rewritten; a page with 2+ is sent back.
            for n in range(max(first_new, 3), len(pages) + 1):
                words = _v8mod._G().grown_up_words(pages[n - 1], self._safe_child_age(request.age), str(request.storyLanguageCode or "en"))
                if not words:
                    continue
                existing = next((t for t in forced if t["page"] == n), None)
                if existing:
                    existing["fix"] += " " + _v8mod._G().grown_up_fix(words)
                elif len(words) >= 2 and len(record.get("grown_up_pages", [])) < 2:
                    forced.append({"page": n, "problem": "Words too old for this age: " + ", ".join(words) + ".",
                                   "fix": _v8mod._G().grown_up_fix(words)})
                    record.setdefault("grown_up_pages", []).append(n)
                record.setdefault("grown_up_words", {})[str(n)] = words
        forced = [t for t in forced if t["page"] > early_page]
        forced_pages = {t["page"] for t in forced}
        editor_extra = [t for t in targets if t["page"] not in forced_pages and t["page"] > early_page]
        targets = sorted(forced + editor_extra[:max(0, _quality.MAX_REWRITE_PAGES + 1 - len(forced))], key=lambda t: t["page"])
        record["rewrite_requested"] = [{"page": t["page"], "problem": t["problem"][:160]} for t in targets]

        # Pages the editor is happy with go live straight away, up to the first page being rewritten
        # (never the final page, which still has its review).
        flagged = {t["page"] for t in targets}
        ready_to = max(len(working_pages), early_page)
        while ready_to + 1 < min(len(pages) + 1, expected_pages) and (ready_to + 1) not in flagged:
            ready_to += 1
        if early_page and ready_to == early_page:
            record["published_before_rewrite"] = early_page
        elif ready_to > len(working_pages) and not (first_new == 2 and first_new in leaks):
            self._publish_partial_story_pages(
                story_id=story_id, user_id=user_id, working_pages=pages[:ready_to],
                expected_pages=expected_pages, generation_error=None,
            )
            record["published_before_rewrite"] = ready_to

        # Rewrite only the flagged pages, each re-validated; failures keep the draft page.
        accepted: list[int] = list(early_fixed)
        if targets:
            t_rw = time.time()
            accepted += await self._apply_page_rewrites(
                request, companion, title, pages, targets, expected_pages, complete, record,
                timeout=_quality.REWRITE_TIMEOUT_SECONDS,
            )
            record["rewrite_ms"] = int((time.time() - t_rw) * 1000)
        record["rewritten_pages"] = sorted(accepted)

        # A page that still says the moral word is never published: cut the draft there
        # and let the normal page-by-page path write it and the pages after it.
        still_leaking = [n for n in leaks if n not in accepted]
        if still_leaking:
            cut = min(still_leaking)
            pages = pages[:cut - 1]
            complete = False
            record["cut_at_page"] = cut
            if len(pages) <= len(working_pages):
                record["status"] = "draft_unusable_moral_word"
                record["total_ms"] = int((time.time() - t_start) * 1000)
                _quality.trace_set(request, "draft_revise", record)
                print(f"[QUALITY] draft_revise moral_word_on_page_{cut} falling_back_to_page_by_page")
                return []

        # Keep the established Page 7 review as the final safety net.
        final_ok, semantic_ok = True, True
        if complete:
            final_ok, final_reason = self._validate_final_page(pages[-1], pages[:-1], request.storyLanguageCode, request=request)
            if final_ok:
                try:
                    semantic_ok, semantic_reason, _changes, checks = await self._review_final_page_semantics(
                        request=request, title=title, existing_pages=pages[:-1], candidate_page=pages[-1],
                    )
                    _quality.trace_event(
                        request, "page7_review", attempt=0, valid=bool(semantic_ok), reason=str(semantic_reason)[:200],
                        failed=[k for k, v in (checks or {}).items() if not v],
                    )
                except Exception as exc:
                    semantic_ok = True
                    record["page7_review_error"] = str(exc)[:160]
        record["total_ms"] = int((time.time() - t_start) * 1000)
        if complete and (not final_ok or not semantic_ok):
            record["status"] = "revised_page7_regenerated_normally"
            _quality.trace_set(request, "draft_revise", record)
            print("[QUALITY] draft_revise page7_failed_review regenerating_page7_normally")
            return pages[len(working_pages):-1]
        base = "revised" if accepted else "draft_accepted"
        record["status"] = base if complete else f"{base}_partial"
        _quality.trace_set(request, "draft_revise", record)
        print(f"[QUALITY] draft_revise status={record['status']} pages={len(pages)} rewritten={accepted} ms={record['total_ms']}")
        return pages[len(working_pages):]

    async def _score_story(self, request: GenerateStoryRequest, title: str, pages: list[str]) -> None:
        """Fix 2: score the finished story (score only; pages are already live)."""
        if not _quality.bedtime_switch_on("BEDTIME_STORY_SCORE_ENABLED"):
            _quality.trace_set(request, "score_status", "disabled")
            return
        if not self._quality_layer_applies(request, _quality.SCORE_MIN_AGE):
            _quality.trace_set(request, "score_status", "not_applicable")
            return
        t_start = time.time()
        try:
            prompt = _quality.build_score_prompt(
                request, title, pages, self._moral_requested(request), self._safe_child_age(request.age),
                age_standard=self._age_standard(request),
            )
            # 2 Dec 2026: on slow days stories went unscored. Bedtime scores on the backup model then (same rubric).
            use_backup = self._v8_applies(request) and _quality.slow_evening(request)
            for score_try in range(2):
                token = _quality.SLOW_BACKUP_MODEL_CTX.set(_quality.slow_backup_model()) if use_backup else None
                try:
                    response = await asyncio.wait_for(
                        asyncio.to_thread(
                            self._gen("scorer", request), prompt, _quality.score_response_schema(), 1200
                        ),
                        timeout=_quality.SCORE_TIMEOUT_SECONDS,
                    )
                    break
                except asyncio.TimeoutError:
                    if use_backup or not self._v8_applies(request):
                        raise
                    _quality.mark_slow_evening(request, "scorer")
                    use_backup = True
                finally:
                    if token is not None:
                        _quality.SLOW_BACKUP_MODEL_CTX.reset(token)
            if use_backup:
                _quality.trace_set(request, "score_model", _quality.slow_backup_model())
            result = self._clean_json_response(getattr(response, "text", "") or "")
            score = _quality.summarise_score(result)
            if score.get("overall") is None:
                raise ValueError("score response had no criteria")
            _quality.trace_set(request, "score", score)
            _quality.trace_set(request, "score_status", "ok")
            print(f"[QUALITY] story_score overall={score['overall']} weakest_page={score.get('weakest_page')}")
        except Exception as exc:
            _quality.trace_set(request, "score_status", f"failed:{str(exc)[:160]}")
            print(f"[QUALITY] story_score_failed error={str(exc)[:200]}")
        finally:
            _quality.trace_set(request, "score_ms", int((time.time() - t_start) * 1000))

    def freshen_page_one_names(self, request: GenerateStoryRequest, story_data: Dict[str, Any]) -> None:
        """Swap overused/recent names out of the title and Page 1 before they are saved or shown."""
        try:
            if self._is_canon_request(request) or self._is_folk_adventure_request(request):
                return
            pages = story_data.get("pages") or []
            if not pages:
                return
            history = _quality.get_state(request).get("history") or {}
            banned = _quality.avoid_names_for(request, history, story_data.get("companion"))
            title, page_one, mapping = _quality.freshen_page_one_names(
                str(story_data.get("title") or ""), str(pages[0]), banned,
                extra_avoid=history.get("names") or [],
            )
            if mapping:
                story_data["title"] = title
                pages[0] = page_one
                story_data["pages"] = pages
                _quality.trace_set(request, "page1_renamed", mapping)
                print(f"[QUALITY] page1_names_freshened mapping={mapping}")
            _quality.trace_set(request, "title_overused_words", _quality.overused_title_words_in(story_data.get("title")))
        except Exception as exc:
            print(f"[QUALITY] page1_name_freshness_failed error={str(exc)[:200]}")

    def _freshen_continuation_names(
        self, request: GenerateStoryRequest, pages: list[str], working_pages: list[str], companion: Optional[dict]
    ) -> list[str]:
        """Swap overused names a continuation page introduced (e.g. a pony called Sparkle)."""
        try:
            state = _quality.get_state(request)
            history = state.get("history") or {}
            banned = _quality.avoid_names_for(request, history, companion)
            keep_text = (working_pages[0] if working_pages else "") + "\n" + _quality.plan_text(state.get("plan") or {})
            pages, added = _quality.freshen_continuation_names(
                list(pages), banned, state, keep_text=keep_text, extra_avoid=history.get("names") or [],
            )
            if added:
                renamed = _quality.get_trace(request).setdefault("continuation_renamed", {})
                renamed.update(added)
                print(f"[QUALITY] continuation_names_freshened mapping={added}")
            return pages
        except Exception as exc:
            print(f"[QUALITY] continuation_name_freshness_failed error={str(exc)[:200]}")
            return pages

    def _remember_story(self, request: GenerateStoryRequest, story_id: str, user_id: str, title: str,
                        metadata: Optional[dict]) -> None:
        """Keep this Bedtime story's labels (no text) after it leaves the library. Never breaks saving."""
        if self._is_canon_request(request) or self._is_folk_adventure_request(request):
            return
        if getattr(request, "storyWorldSlug", None):
            return
        try:
            client = getattr(getattr(self, "story_repo", None), "client", None)
            if client is None or not user_id:
                return
            row = _quality.story_memory_row(
                request, story_id, user_id, title, (metadata or {}).get("characters") if isinstance(metadata, dict) else None,
            )
            client.table(_quality.STORY_MEMORY_TABLE).insert(row).execute()
            _quality.trace_set(request, "story_memory_saved", True)
        except Exception as exc:
            _quality.trace_set(request, "story_memory_saved", f"failed:{str(exc)[:120]}")
            print(f"[QUALITY] story_memory_save_failed story_id={story_id} error={str(exc)[:200]}")

    def persist_generation_trace(self, request: GenerateStoryRequest, story_id: str, user_id: str) -> None:
        """Fix 5: save the trace. Never breaks story saving (e.g. before migration)."""
        try:
            trace = _quality.get_trace(request)
            trace["persisted_at_epoch"] = round(time.time(), 3)
            # Seconds after Page 1 appeared at which each page count was first shown (10 Nov 2026).
            started = trace.get("background_start_epoch")
            shown = _PAGE_SHOWN_LOG.get(story_id) or {}
            if started and shown:
                trace["page_shown_s"] = {str(n): round(t - started, 1) for n, t in sorted(shown.items())}
            self.story_repo.update(story_id, user_id, {"generation_trace": trace})
        except Exception as exc:
            print(f"[QUALITY] generation_trace_persist_failed story_id={story_id} error={str(exc)[:200]}")

    async def complete_story_background(
        self,
        request: GenerateStoryRequest,
        user_id: str,
        story_id: str,
        title: str,
        current_pages: list[str],
        companion: Optional[dict],
        expected_pages: int,
    ) -> None:
        start_total = time.time()
        _quality.trace_set(request, "background_start_epoch", round(start_total, 3))
        print(f"[PERF] complete_story_background START story_id={story_id}")

        # Migrated Canon stories are already complete editorial content. Publish
        # the stored pages directly and return before any Gemini continuation or
        # semantic completion/metadata calls can run.
        fixed_canon = self._fixed_canon_story(request)
        if fixed_canon:
            all_pages = fixed_canon['pages']
            fixed_expected_pages = len(all_pages)
            full_text = '\n\n'.join(all_pages)

            self.story_repo.update(
                story_id,
                user_id,
                {
                    'pages': all_pages,
                    'full_text': full_text,
                    'generation_status': 'complete',
                    'expected_pages': fixed_expected_pages,
                    'generation_error': None,
                },
            )

            print(
                "[PERF] fixed_canon_story_complete "
                f"story_id={story_id} "
                f"slug={fixed_canon['anchor_slug']} "
                f"language={fixed_canon['language_code']} "
                f"version={fixed_canon['version']} "
                f"pages={fixed_expected_pages} "
                f"total={time.time() - start_total:.2f}s"
            )
            return

        # Canon Story Worlds must never fall through to Gemini continuation.
        # Missing fixed production data is an editorial/release failure, not a
        # prompt-generation opportunity. Mark the persisted story failed and
        # stop. Bedtime Stories continue through the existing background path.
        if self._is_canon_request(request):
            self.story_repo.update(
                story_id,
                user_id,
                {
                    'generation_status': 'failed',
                    'generation_error': 'missing_approved_frozen_canon_master',
                },
            )
            print(
                '[STORY_WORLD_CANON_FAIL_CLOSED] '
                f'story_id={story_id} reason=missing_approved_frozen_canon_master'
            )
            return

        is_dynamic_canon = False
        try:
            if not self.model:
                if self._is_canon_request(request):
                    raise RuntimeError("Canonical Story Worlds background generation requires Gemini")
                remaining = [
                    f"On the next part of the path, {request.childName} found a small kindness waiting to be shared.",
                    f"The adventure took one surprising turn, and {request.childName} used the chosen moral to put things right.",
                    f"The problem was solved, but one small sign hinted that another adventure might be waiting for another day.",
                ]
                while len(current_pages) + len(remaining) < expected_pages:
                    remaining.append(f"A peaceful little moment helped {request.childName} feel even calmer.")
            else:
                remaining_count = max(expected_pages - len(current_pages), 0)
                if not is_dynamic_canon and remaining_count <= 0:
                    self.story_repo.update(story_id, user_id, {
                        'generation_status': 'complete',
                        'expected_pages': expected_pages,
                        'generation_error': None,
                    })
                    return

                remaining = []
                working_pages = (
                    postprocess_story_pages(current_pages)
                    if is_dynamic_canon
                    else postprocess_story_pages(current_pages)[:expected_pages]
                )
                draft_pending = (
                    not is_dynamic_canon
                    and len(working_pages) == 1
                    and expected_pages > 3
                    and self._draft_revise_applies(request)
                )
                if not is_dynamic_canon:
                    await self._ensure_story_plan(request, title, working_pages, companion, background_check=draft_pending)
                    # Save in stages so an interrupted task still leaves the plan on record.
                    _quality.trace_set(request, "final_status", "planning_done")
                    self.persist_generation_trace(request, story_id, user_id)

                while is_dynamic_canon or len(working_pages) < expected_pages:
                    # Draft-and-revise: Page 2 is written and shown the normal way first;
                    # Pages 3-7 are then drafted and revised while Page 2 is read aloud.
                    if draft_pending and len(working_pages) >= 2:
                        draft_pending = False
                        await self._await_background_plan_check(request)
                        drafted = await self._draft_and_revise_pages(
                            request, companion, title, working_pages, story_id, user_id, expected_pages,
                        )
                        if drafted:
                            combined = postprocess_story_pages([*working_pages, *drafted])
                            combined = self._sanitize_standard_bedtime_language_pages(request, combined)
                            added = combined[len(working_pages):expected_pages]
                            working_pages = combined[:expected_pages]
                            remaining.extend(added)
                            if len(working_pages) < expected_pages:
                                self._publish_partial_story_pages(
                                    story_id=story_id, user_id=user_id, working_pages=working_pages,
                                    expected_pages=expected_pages, generation_error=None,
                                )
                            continue
                    preferred_batch_count = (
                        1
                        if is_dynamic_canon
                        else min(BACKGROUND_PAGE_BATCH_SIZE, expected_pages - len(working_pages))
                    )
                    next_page_number = len(working_pages) + 1
                    batch_pages: list[str] = []
                    last_batch_error: Optional[str] = None

                    # Progressive fallback: try the normal 3-page batch first,
                    # then 2 pages, then 1 page. This reduces Gemini truncation
                    # risk on later pages without changing Page-1-first flow.
                    for batch_count in range(preferred_batch_count, 0, -1):
                        try:
                            print(
                                f"[PERF] remaining_pages_attempt story_id={story_id} "
                                f"next_page={next_page_number} count={batch_count}"
                            )
                            batch_pages = await self._generate_remaining_pages_batch(
                                request=request,
                                companion=companion,
                                title=title,
                                working_pages=working_pages,
                                batch_count=batch_count,
                            )
                            print(
                                f"[PERF] remaining_pages_attempt SUCCESS story_id={story_id} "
                                f"next_page={next_page_number} count={batch_count}"
                            )
                            break
                        except Exception as batch_exc:
                            last_batch_error = str(batch_exc)
                            print(
                                f"[PERF] remaining_pages_attempt FAILED story_id={story_id} "
                                f"next_page={next_page_number} count={batch_count} error={last_batch_error[:300]}"
                            )
                            _quality.trace_event(
                                request, "page_batch_failed", page=next_page_number,
                                error=last_batch_error[:200],
                            )

                    if not batch_pages:
                        # Immediate provider attempts for this exact next page
                        # have been exhausted. A transient HTTP-200/empty-text
                        # Gemini response must not permanently strand a story at
                        # 4/7 (or any other partial count), so keep the existing
                        # playable pages published and perform a small number of
                        # delayed recovery cycles for the SAME next page.
                        #
                        # Each recovery call still uses the existing
                        # _generate_remaining_pages_batch validation/retry logic;
                        # we do not weaken page quality, Canon checks, or invent
                        # fallback story text.
                        safe_pages = postprocess_story_pages(working_pages or current_pages)
                        if not is_dynamic_canon:
                            safe_pages = safe_pages[:expected_pages]

                        if safe_pages:
                            self._publish_partial_story_pages(
                                story_id=story_id,
                                user_id=user_id,
                                working_pages=safe_pages,
                                expected_pages=expected_pages,
                                generation_error=(
                                    last_batch_error
                                    or "Background continuation did not produce usable pages"
                                ),
                            )

                        for recovery_attempt in range(
                            1,
                            BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS + 1,
                        ):
                            delay_seconds = (
                                BACKGROUND_CONTINUATION_RECOVERY_DELAY_SECONDS
                                * recovery_attempt
                            )
                            print(
                                f"[PERF] remaining_pages_recovery WAIT story_id={story_id} "
                                f"next_page={next_page_number} "
                                f"attempt={recovery_attempt}/"
                                f"{BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS} "
                                f"delay={delay_seconds:.2f}s "
                                f"previous_error={(last_batch_error or 'unknown')[:220]}"
                            )
                            await asyncio.sleep(delay_seconds)

                            try:
                                print(
                                    f"[PERF] remaining_pages_recovery TRY story_id={story_id} "
                                    f"next_page={next_page_number} "
                                    f"attempt={recovery_attempt}/"
                                    f"{BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS}"
                                )
                                batch_pages = await self._generate_remaining_pages_batch(
                                    request=request,
                                    companion=companion,
                                    title=title,
                                    working_pages=working_pages,
                                    batch_count=1,
                                )
                                print(
                                    f"[PERF] remaining_pages_recovery SUCCESS story_id={story_id} "
                                    f"next_page={next_page_number} "
                                    f"attempt={recovery_attempt}/"
                                    f"{BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS}"
                                )
                                break
                            except Exception as recovery_exc:
                                last_batch_error = str(recovery_exc)
                                print(
                                    f"[PERF] remaining_pages_recovery FAILED story_id={story_id} "
                                    f"next_page={next_page_number} "
                                    f"attempt={recovery_attempt}/"
                                    f"{BACKGROUND_CONTINUATION_RECOVERY_ATTEMPTS} "
                                    f"error={last_batch_error[:300]}"
                                )

                        if not batch_pages and self._v8_applies(request):
                            # Bedtime (1 Dec 2026): never leave a story stuck. One last, long try on the backup model.
                            try:
                                _quality.trace_event(request, "last_chance", page=next_page_number,
                                                     model=_quality.slow_backup_model())
                                print(f"[PERF] remaining_pages_last_chance story_id={story_id} next_page={next_page_number}")
                                batch_pages = await self._generate_remaining_pages_batch(
                                    request=request,
                                    companion=companion,
                                    title=title,
                                    working_pages=working_pages,
                                    batch_count=1,
                                    timeout_seconds=_quality.BEDTIME_LAST_CHANCE_TIMEOUT_SECONDS,
                                    max_attempts_override=2,
                                    force_backup=True,
                                )
                            except Exception as last_exc:
                                last_batch_error = str(last_exc)
                                print(f"[PERF] remaining_pages_last_chance FAILED story_id={story_id} error={last_batch_error[:300]}")

                        if not batch_pages:
                            # Preserve the old safe failure mode after bounded
                            # recovery is genuinely exhausted: keep the usable
                            # pages partial rather than marking the story failed.
                            safe_pages = postprocess_story_pages(working_pages or current_pages)
                            if not is_dynamic_canon:
                                safe_pages = safe_pages[:expected_pages]
                            if safe_pages:
                                self._publish_partial_story_pages(
                                    story_id=story_id,
                                    user_id=user_id,
                                    working_pages=safe_pages,
                                    expected_pages=expected_pages,
                                    generation_error=(
                                        last_batch_error
                                        or "Background continuation recovery exhausted"
                                    ),
                                )
                                print(
                                    f"[PERF] complete_story_background PAUSED_AFTER_RECOVERY "
                                    f"story_id={story_id} "
                                    f"pages={len(safe_pages)}/{expected_pages} "
                                    f"total={time.time() - start_total:.2f}s"
                                )
                                _quality.trace_set(request, "final_status", "partial_paused_after_recovery")
                                self.persist_generation_trace(request, story_id, user_id)
                                return
                            raise ValueError(
                                last_batch_error
                                or "Background continuation produced no usable pages"
                            )

                    combined_pages = postprocess_story_pages([*working_pages, *batch_pages])
                    # Standard Bedtime only: postprocess_story_pages() runs after the
                    # generation-time language sanitizer and can reintroduce an orphaned
                    # quote/attribution paragraph break. Re-apply the existing narrow
                    # language repair at this final postprocess boundary before partial
                    # publication. Canon/Folk Adventure remain untouched.
                    if not is_dynamic_canon:
                        combined_pages = self._sanitize_standard_bedtime_language_pages(
                            request, combined_pages
                        )
                    working_pages = combined_pages if is_dynamic_canon else combined_pages[:expected_pages]
                    remaining.extend(batch_pages)

                    if is_dynamic_canon:
                        # Canon may explicitly signal an ending with The End.
                        # Also review periodically from Page 6 onward so a model
                        # that forgets the marker cannot keep expanding a story
                        # that has already completed its protected source.
                        candidate_has_end = bool(
                            re.search(r"The End\.\s*$", working_pages[-1], flags=re.IGNORECASE)
                        )
                        page_count_now = len(working_pages)
                        # Once Canon reaches the normal completion-review window,
                        # review EVERY newly generated page. A canonical ending can
                        # naturally land on Page 7, 9, 11, etc. Waiting for only
                        # Page 6/even-numbered reviews can generate one unnecessary
                        # duplicate continuation page before finality is recognised.
                        # This remains background-only and does not affect Page 1
                        # generation or early narration startup.
                        # Review semantic Canon completion after every newly accepted
                        # dynamic Canon continuation page. A short protected folktale
                        # can legitimately complete before the old Page-6 review window.
                        # Delaying completion review caused the backend to request a
                        # non-existent next page even when all required events and the
                        # required ending were already complete. This remains Canon-only;
                        # fixed seven-page Bedtime Stories do not use this branch.
                        periodic_completion_check = True
                        should_review_completion = True

                        if should_review_completion:
                            canon_complete, canon_reason = await self._canon_can_finish_on_current_page(
                                request=request,
                                title=title,
                                pages=working_pages,
                            )
                            print(
                                f"[PERF] canon_dynamic_completion_review story_id={story_id} "
                                f"pages={page_count_now} marker={candidate_has_end} "
                                f"periodic={periodic_completion_check} "
                                f"complete={canon_complete} reason={canon_reason[:220]!r}"
                            )
                            if canon_complete:
                                working_pages[-1] = self._ensure_the_end(working_pages[-1])
                                remaining = working_pages[len(current_pages):]
                                expected_pages = len(working_pages)
                                break

                            if candidate_has_end:
                                # The model ended too early. Remove only the
                                # closing marker and continue the same Canon.
                                working_pages[-1] = self._ending_text_without_marker(working_pages[-1])
                                remaining = working_pages[len(current_pages):]

                        # Abnormal runaway protection. This is NOT a Canon
                        # writing target: if twelve pages still fail semantic
                        # completion, fail partial rather than inventing or
                        # compressing a false ending and incurring unbounded TTS.
                        if page_count_now >= CANON_DYNAMIC_ABNORMAL_PAGE_LIMIT:
                            error = (
                                f"Canon exceeded abnormal page limit "
                                f"{CANON_DYNAMIC_ABNORMAL_PAGE_LIMIT} without semantic completion"
                            )
                            self._publish_partial_story_pages(
                                story_id=story_id,
                                user_id=user_id,
                                working_pages=working_pages,
                                expected_pages=page_count_now,
                                generation_error=error,
                            )
                            print(
                                f"[PERF] canon_dynamic_runaway_guard STOP story_id={story_id} "
                                f"pages={page_count_now} error={error}"
                            )
                            return

                        # Early expected_pages is deliberately provisional. Once
                        # Canon reaches/exceeds it, expand by one so text polling
                        # advertises that another page is still coming.
                        if len(working_pages) >= expected_pages:
                            expected_pages = len(working_pages) + 1

                        self._publish_partial_story_pages(
                            story_id=story_id,
                            user_id=user_id,
                            working_pages=working_pages,
                            expected_pages=expected_pages,
                            generation_error=None,
                        )
                    elif len(working_pages) < expected_pages:
                        # Standard Bedtime Stories retain the established fixed
                        # seven-page partial-publish behaviour unchanged.
                        self._publish_partial_story_pages(
                            story_id=story_id,
                            user_id=user_id,
                            working_pages=working_pages,
                            expected_pages=expected_pages,
                            generation_error=None,
                        )

            all_pages = postprocess_story_pages([*current_pages, *remaining])
            if not is_dynamic_canon:
                # Final Standard Bedtime persistence boundary. Keep the stored pages
                # identical to the already-approved prose except for the existing
                # deterministic English quote/attribution repair (and existing
                # language-only cleanup). This prevents a later postprocess pass from
                # undoing the v5 repair before the reader receives the page.
                all_pages = self._sanitize_standard_bedtime_language_pages(
                    request, all_pages
                )[:expected_pages]
            if not is_dynamic_canon and len(all_pages) < expected_pages:
                safe_pages = postprocess_story_pages(all_pages or current_pages)[:expected_pages]
                if safe_pages:
                    self._publish_partial_story_pages(
                        story_id=story_id,
                        user_id=user_id,
                        working_pages=safe_pages,
                        expected_pages=expected_pages,
                        generation_error=f"Remaining generation produced only {len(safe_pages)} of {expected_pages} pages",
                    )
                    print(
                        f"[PERF] complete_story_background PARTIAL_ONLY story_id={story_id} "
                        f"pages={len(safe_pages)}/{expected_pages} total={time.time() - start_total:.2f}s"
                    )
                    _quality.trace_set(request, "final_status", "partial_partial_only")
                    self.persist_generation_trace(request, story_id, user_id)
                    return
                raise ValueError(f"Remaining generation produced only {len(all_pages)} of {expected_pages} pages")

            full_text = '\n\n'.join(all_pages)
            update_payload = {
                'pages': all_pages,
                'full_text': full_text,
                'generation_status': 'complete',
                'expected_pages': expected_pages,
                'generation_error': None,
            }

            # Make pages 2+ available immediately. Metadata is useful for the
            # library, but it must never delay the reader/polling flow.
            t_update = time.time()
            print(f"[PERF] story_update_complete START story_id={story_id}")
            self.story_repo.update(story_id, user_id, update_payload)
            _PAGE_SHOWN_LOG.setdefault(story_id, {}).setdefault(len(all_pages), time.time())
            print(f"[PERF] story_update_complete DONE story_id={story_id} total={time.time() - t_update:.2f}s")

            try:
                t_metadata = time.time()
                print(f"[PERF] metadata_extract START story_id={story_id}")
                metadata = await self.extract_metadata(title, full_text)
                print(f"[PERF] metadata_extract DONE story_id={story_id} total={time.time() - t_metadata:.2f}s")
                t_metadata_update = time.time()
                print(f"[PERF] metadata_update START story_id={story_id}")
                self.story_repo.update(story_id, user_id, {
                    'story_summary': metadata.get('summary', ''),
                    'characters': metadata.get('characters', []),
                    'setting': metadata.get('setting', ''),
                })
                print(f"[PERF] metadata_update DONE story_id={story_id} total={time.time() - t_metadata_update:.2f}s")
            except Exception as metadata_exc:
                print(f"[PERF] metadata_extract skipped story_id={story_id}: {metadata_exc}")

            if not is_dynamic_canon:
                self._remember_story(request, story_id, user_id, title, locals().get("metadata"))
                try:
                    _banned = _quality.avoid_names_for(
                        request, _quality.get_state(request).get("history") or {}, companion
                    )
                    _quality.trace_set(request, "banned_names_in_story", [
                        name for name in _quality.banned_names_in_text(" ".join(all_pages[1:]), _banned)
                        if not _quality.banned_names_in_text(all_pages[0] if all_pages else "", [name])
                    ])
                except Exception:
                    pass
                _quality.trace_set(request, "final_status", "pages_complete_scoring")
                _quality.trace_set(request, "background_seconds", round(time.time() - start_total, 2))
                self.persist_generation_trace(request, story_id, user_id)
                await self._score_story(request, title, all_pages)
                _quality.trace_set(request, "final_status", "complete")
                _quality.trace_set(request, "background_seconds", round(time.time() - start_total, 2))
                self.persist_generation_trace(request, story_id, user_id)

            print(f"[PERF] complete_story_background DONE story_id={story_id} pages={len(all_pages)} total={time.time() - start_total:.2f}s")
        except Exception as exc:
            print(f"[PERF] complete_story_background FAILED story_id={story_id}: {exc}")
            if not self._is_canon_request(request):
                _quality.trace_set(request, "final_status", f"failed:{str(exc)[:200]}")
                self.persist_generation_trace(request, story_id, user_id)
            try:
                safe_pages = postprocess_story_pages(current_pages)[:expected_pages]
                if safe_pages:
                    self._publish_partial_story_pages(
                        story_id=story_id,
                        user_id=user_id,
                        working_pages=safe_pages,
                        expected_pages=expected_pages,
                        generation_error=str(exc),
                    )
                    return

                self.story_repo.update(story_id, user_id, {
                    'generation_status': 'failed',
                    'expected_pages': expected_pages,
                    'generation_error': str(exc)[:500],
                })
            except Exception as update_exc:
                print(f"[PERF] failed to persist generation failure story_id={story_id}: {update_exc}")

    async def generate_story(self, request: GenerateStoryRequest, subscription: SubscriptionResponse) -> Dict[str, Any]:
        start_total = time.time()
        print("[PERF] ========================================")
        print(f"[PERF] generate_story START lang={request.storyLanguageCode} duration={request.durationMin}")

        companion = self._select_companion(request, subscription)
        print(f"[PERF] companion selected in {time.time() - start_total:.2f}s has_companion={bool(companion)}")

        if not self.model:
            pages = [
                f"Once upon a time, {request.childName} discovered a quiet little path full of wonder.",
                f"The path led to a gentle adventure about {request.customTheme or self._localized_theme_label(request.theme, request.storyLanguageCode)}, where kindness mattered most.",
                f"Soon, everything grew peaceful again, and {request.childName} felt calm enough for sleep.",
            ]
            print(f"[PERF] fallback story returned in {time.time() - start_total:.2f}s")
            print("[PERF] ========================================")
            return {'title': f"{request.childName}'s Bedtime Adventure", 'pages': postprocess_story_pages(pages), 'companion': companion}

        t_prompt = time.time()
        prompt = self._build_prompt(request, companion)
        print(f"[PERF] prompt built in {time.time() - t_prompt:.2f}s chars={len(prompt)}")

        t_gemini = time.time()
        response = self._gen("other", request)(
            prompt,
            self._story_response_schema(7, include_title=True),
        )
        print(f"[PERF] Gemini generate_content took {time.time() - t_gemini:.2f}s")

        response_text = getattr(response, 'text', None)
        if not response_text or not isinstance(response_text, str):
            print(f"[PERF] generate_story FAILED no response text total={time.time() - start_total:.2f}s")
            print("[PERF] ========================================")
            raise HTTPException(status_code=500, detail='Failed to generate story')

        t_clean = time.time()
        print(f"[PERF] cleaning took {time.time() - t_clean:.2f}s response_chars={len(response_text)}")

        t_parse = time.time()
        story_data = self._clean_json_response(response_text)
        print(f"[PERF] JSON parse took {time.time() - t_parse:.2f}s")

        if not isinstance(story_data, dict) or 'title' not in story_data or 'pages' not in story_data:
            print(f"[PERF] generate_story FAILED invalid format total={time.time() - start_total:.2f}s")
            print("[PERF] ========================================")
            raise HTTPException(status_code=500, detail='Invalid story format returned by AI')

        t_post = time.time()
        pages = self._sanitize_generated_pages(postprocess_story_pages(story_data.get('pages', [])))
        print(f"[PERF] postprocess took {time.time() - t_post:.2f}s pages_before_trim={len(pages)}")

        # Hard guard for production performance: Gemini may occasionally exceed
        # the requested page count. Trim to the intended count so narration cost,
        # timing, and reader sync remain predictable.
        intended_page_count = 7
        story_data['pages'] = pages[:intended_page_count]
        if len(story_data['pages']) == intended_page_count:
            story_data['pages'][-1] = self._ensure_the_end(story_data['pages'][-1])
        story_data['companion'] = companion

        total_words = sum(len(str(page).split()) for page in story_data['pages'])
        print(
            f"[PERF] generate_story DONE total={time.time() - start_total:.2f}s "
            f"lang={request.storyLanguageCode} pages={len(story_data['pages'])} words={total_words}"
        )
        print("[PERF] ========================================")
        return story_data

    async def extract_metadata(self, title: str, full_text: str) -> Dict[str, Any]:
        start_total = time.time()
        if not self.model:
            print(f"[PERF] extract_metadata skipped no_model total={time.time() - start_total:.2f}s")
            return {'summary': '', 'characters': [], 'setting': ''}
        prompt = (
            'Analyze this bedtime story and return only valid JSON. '
            'Schema: {"summary":"...","characters":[{"name":"...","description":"...","role":"..."}],"setting":"..."}\n'
            f'Title: {title}\nStory:\n{full_text}'
        )
        try:
            t_gemini = time.time()
            response = await asyncio.to_thread(
                self._gen("other", None),
                prompt,
                self._metadata_response_schema(),
            )
            print(f"[PERF] extract_metadata Gemini took {time.time() - t_gemini:.2f}s")
            text = getattr(response, 'text', '')
            if not text or not isinstance(text, str):
                print(f"[PERF] extract_metadata empty_response total={time.time() - start_total:.2f}s")
                return {'summary': '', 'characters': [], 'setting': ''}
            result = self._clean_json_response(text)
            print(f"[PERF] extract_metadata DONE total={time.time() - start_total:.2f}s")
            return result
        except Exception as exc:
            print(f"[PERF] extract_metadata FAILED total={time.time() - start_total:.2f}s error={exc}")
            return {'summary': '', 'characters': [], 'setting': ''}

    def validate_story_limits(self, user_id: str, subscription: SubscriptionResponse) -> None:
        tier = SUBSCRIPTION_TIERS['premium' if subscription.is_premium else 'free']
        week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        stories_this_week = self.story_repo.count_since(user_id, week_ago)
        if tier['weekly_story_limit'] is not None and stories_this_week >= tier['weekly_story_limit']:
            raise HTTPException(status_code=403, detail={'error': 'story_limit_reached', 'message': "You've created 2 free stories this week. Upgrade to create unlimited bedtime stories.", 'upgrade_required': True})
        stories_saved = self.story_repo.count_all(user_id)
        if tier['max_saved_stories'] is not None and stories_saved >= tier['max_saved_stories']:
            raise HTTPException(status_code=403, detail={'error': 'storage_limit', 'message': "You've reached the maximum number of saved stories.", 'upgrade_required': True})
